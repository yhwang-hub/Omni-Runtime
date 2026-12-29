#!/usr/bin/env python3
"""Export HuggingFace / LeRobot Pi0.5 checkpoints (e.g. pi05-libero) to Omni-Runtime GGUF.

Runs offline in the MultimodalModels uv environment (only numpy + gguf + stdlib;
no PyTorch required) and writes a single self-contained BF16 GGUF containing:
  - SigLIP So400m vision encoder (27 layers, patch=14, 224x224, HWC-packed patch proj)
  - Multimodal projector (1152 -> 2048)
  - PaliGemma VLM backbone (18 layers, Gemma-2B 8Q/1KV d=256, GeGLU, pre-folded +1 RMSNorm)
  - Gemma-300M Flow-Matching Action Expert (18 layers, adaRMS + time MLP in F32)
  - State/Action normalization statistics (MEAN_STD & QUANTILES) and PaliGemma BPE tokenizer
"""

from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gguf
import numpy as np


DEFAULT_MODEL_PATH = Path(
    "/home/wangyh/workspace/MultimodalModels/VLA/pi0.5/pi05-libero"
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "model" / "pi05-libero"
DEFAULT_OUTPUT_NAME = "pi05-libero-BF16.gguf"
DEFAULT_TOKENIZER_URLS = (
    "https://www.modelscope.cn/models/google/paligemma-3b-pt-224/resolve/master/tokenizer.json",
    "https://hf-mirror.com/google/paligemma-3b-pt-224/resolve/main/tokenizer.json",
)

ARCH = "pi05"
GGUF_TYPE_BF16 = gguf.GGMLQuantizationType.BF16


class SafetensorsMmap:
    """Zero-copy mmap reader supporting BF16 and F32 safetensors without PyTorch."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Missing safetensors file: {path}")
        self._handle = open(path, "rb")
        self._mm = mmap.mmap(self._handle.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self._mm[:8])[0]
        self._header: Dict[str, Any] = json.loads(self._mm[8 : 8 + header_len])
        self._data_offset = 8 + header_len

    def keys(self) -> List[str]:
        return [k for k in self._header.keys() if k != "__metadata__"]

    def shape(self, name: str) -> List[int]:
        return [int(x) for x in self._header[name]["shape"]]

    def has(self, name: str) -> bool:
        return name in self._header

    def get_f32(self, name: str) -> np.ndarray:
        meta = self._header[name]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(self._mm)[self._data_offset + start : self._data_offset + end]
        if dtype == "F32":
            return np.array(np.frombuffer(buf, dtype=np.float32).reshape(shape), copy=True)
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def get_bf16_u16(self, name: str) -> np.ndarray:
        meta = self._header[name]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(self._mm)[self._data_offset + start : self._data_offset + end]
        if dtype == "BF16":
            return np.ascontiguousarray(np.frombuffer(buf, dtype=np.uint16).reshape(shape))
        if dtype == "F32":
            return f32_to_bf16_u16(np.frombuffer(buf, dtype=np.float32).reshape(shape))
        if dtype == "F16":
            return f32_to_bf16_u16(np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32))
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def close(self) -> None:
        self._mm.close()
        self._handle.close()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def add_raw_bf16(writer: gguf.GGUFWriter, name: str, arr_u16: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(arr_u16)
    raw = contiguous.view(np.uint8).view(np.int8)
    writer.add_tensor(name, raw, raw_shape=contiguous.shape, raw_dtype=GGUF_TYPE_BF16)


def resolve_tokenizer_json(source_dir: Path, explicit_path: Optional[Path], cache_dir: Path) -> Path:
    candidates = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    candidates.extend([
        source_dir / "tokenizer.json",
        source_dir / "tokenizer" / "tokenizer.json",
        cache_dir / "tokenizer.json",
        Path("/tmp/paligemma_tokenizer.json"),
    ])
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 1000:
            return cand

    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "tokenizer.json"
    last_err: Optional[Exception] = None
    for url in DEFAULT_TOKENIZER_URLS:
        try:
            print(f"Downloading PaliGemma tokenizer.json from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Omni-Runtime/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(target, "wb") as out:
                shutil.copyfileobj(resp, out)
            if target.stat().st_size > 1000:
                return target
        except Exception as exc:
            last_err = exc
    raise FileNotFoundError(
        f"Cannot locate or download PaliGemma tokenizer.json (last error: {last_err})"
    )


def add_tokenizer_metadata(writer: gguf.GGUFWriter, tok_path: Path, vocab_size: int) -> None:
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    model = tok.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(f"Expected BPE tokenizer, got {model.get('type')!r}")

    vocab_map: Dict[str, int] = model.get("vocab", {})
    added_tokens: List[dict] = tok.get("added_tokens", [])
    max_id = max(
        max(vocab_map.values(), default=-1),
        max((int(entry["id"]) for entry in added_tokens), default=-1),
        vocab_size - 1,
    )
    total_vocab = max_id + 1
    vocabulary = [f"<|unused_{i}|>" for i in range(total_vocab)]
    token_types = [int(gguf.TokenType.NORMAL)] * total_vocab

    for token_str, token_id in vocab_map.items():
        vocabulary[int(token_id)] = token_str
    for entry in added_tokens:
        tid = int(entry["id"])
        vocabulary[tid] = str(entry["content"])
        if entry.get("special", False):
            token_types[tid] = int(gguf.TokenType.CONTROL)

    merges_raw = model.get("merges", [])
    merges = [
        f"{m[0]} {m[1]}" if isinstance(m, (list, tuple)) else str(m)
        for m in merges_raw
    ]

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(vocabulary)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(2)
    writer.add_eos_token_id(1)
    writer.add_pad_token_id(0)
    writer.add_unk_token_id(3)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)


def detect_prefix(keys: List[str]) -> str:
    for k in keys:
        if k.startswith("model.paligemma_with_expert."):
            return "model."
        if k.startswith("paligemma_with_expert."):
            return ""
    raise ValueError("Cannot detect paligemma_with_expert prefix in safetensors")


def map_tensor_name(key: str, root_prefix: str) -> Optional[str]:
    if not key.startswith(root_prefix):
        return None
    rel = key[len(root_prefix) :]

    # Top-level action / time projections.
    direct_map = {
        "action_in_proj.weight": "expert.action_in.weight",
        "action_in_proj.bias": "expert.action_in.bias",
        "action_out_proj.weight": "expert.action_out.weight",
        "action_out_proj.bias": "expert.action_out.bias",
        "time_mlp_in.weight": "expert.time_mlp_in.weight",
        "time_mlp_in.bias": "expert.time_mlp_in.bias",
        "time_mlp_out.weight": "expert.time_mlp_out.weight",
        "time_mlp_out.bias": "expert.time_mlp_out.bias",
        "state_proj.weight": "expert.state_proj.weight",
        "state_proj.bias": "expert.state_proj.bias",
    }
    if rel in direct_map:
        return direct_map[rel]

    pge = "paligemma_with_expert."
    if not rel.startswith(pge):
        return None
    sub = rel[len(pge) :]

    # Skip tied/unused lm_heads (embed_tokens is already exported).
    if sub in ("paligemma.lm_head.weight", "gemma_expert.lm_head.weight"):
        return None

    # Vision encoder (SigLIP).
    v_pref = "paligemma.model.vision_tower.vision_model."
    if sub.startswith(v_pref):
        v = sub[len(v_pref) :]
        if v == "embeddings.patch_embedding.weight":
            return "vision.patch_embd.weight"
        if v == "embeddings.patch_embedding.bias":
            return "vision.patch_embd.bias"
        if v == "embeddings.position_embedding.weight":
            return "vision.position_embd.weight"
        if v == "post_layernorm.weight":
            return "vision.post_ln.weight"
        if v == "post_layernorm.bias":
            return "vision.post_ln.bias"
        if v.startswith("encoder.layers."):
            parts = v.split(".")
            layer = int(parts[2])
            tail = ".".join(parts[3:])
            tail_map = {
                "layer_norm1.weight": "ln1.weight",
                "layer_norm1.bias": "ln1.bias",
                "layer_norm2.weight": "ln2.weight",
                "layer_norm2.bias": "ln2.bias",
                "self_attn.q_proj.weight": "attn_q.weight",
                "self_attn.q_proj.bias": "attn_q.bias",
                "self_attn.k_proj.weight": "attn_k.weight",
                "self_attn.k_proj.bias": "attn_k.bias",
                "self_attn.v_proj.weight": "attn_v.weight",
                "self_attn.v_proj.bias": "attn_v.bias",
                "self_attn.out_proj.weight": "attn_out.weight",
                "self_attn.out_proj.bias": "attn_out.bias",
                "mlp.fc1.weight": "ffn_up.weight",
                "mlp.fc1.bias": "ffn_up.bias",
                "mlp.fc2.weight": "ffn_down.weight",
                "mlp.fc2.bias": "ffn_down.bias",
            }
            if tail in tail_map:
                return f"vision.blk.{layer}.{tail_map[tail]}"
        return None

    # Multimodal projector.
    mm_pref = "paligemma.model.multi_modal_projector."
    if sub.startswith(mm_pref):
        mm = sub[len(mm_pref) :]
        if mm in ("linear.weight", "linear.bias"):
            return f"mm.{mm}"
        return None

    # PaliGemma VLM backbone.
    lm_pref = "paligemma.model.language_model."
    if sub.startswith(lm_pref):
        lm = sub[len(lm_pref) :]
        if lm == "embed_tokens.weight":
            return "vlm.token_embd.weight"
        if lm == "norm.weight":
            return "vlm.output_norm.weight"
        if lm.startswith("layers."):
            parts = lm.split(".")
            layer = int(parts[1])
            tail = ".".join(parts[2:])
            tail_map = {
                "input_layernorm.weight": "attn_norm.weight",
                "post_attention_layernorm.weight": "ffn_norm.weight",
                "self_attn.q_proj.weight": "attn_q.weight",
                "self_attn.k_proj.weight": "attn_k.weight",
                "self_attn.v_proj.weight": "attn_v.weight",
                "self_attn.o_proj.weight": "attn_out.weight",
                "mlp.gate_proj.weight": "ffn_gate.weight",
                "mlp.up_proj.weight": "ffn_up.weight",
                "mlp.down_proj.weight": "ffn_down.weight",
            }
            if tail in tail_map:
                return f"vlm.blk.{layer}.{tail_map[tail]}"
        return None

    # Gemma Action Expert.
    ex_pref = "gemma_expert.model."
    if sub.startswith(ex_pref):
        ex = sub[len(ex_pref) :]
        if ex == "norm.dense.weight":
            return "expert.output_adarms.weight"
        if ex == "norm.dense.bias":
            return "expert.output_adarms.bias"
        if ex == "norm.weight":
            return "expert.output_norm.weight"
        if ex.startswith("layers."):
            parts = ex.split(".")
            layer = int(parts[1])
            tail = ".".join(parts[2:])
            tail_map = {
                "input_layernorm.dense.weight": "attn_adarms.weight",
                "input_layernorm.dense.bias": "attn_adarms.bias",
                "post_attention_layernorm.dense.weight": "ffn_adarms.weight",
                "post_attention_layernorm.dense.bias": "ffn_adarms.bias",
                "input_layernorm.weight": "attn_norm.weight",
                "post_attention_layernorm.weight": "ffn_norm.weight",
                "self_attn.q_proj.weight": "attn_q.weight",
                "self_attn.k_proj.weight": "attn_k.weight",
                "self_attn.v_proj.weight": "attn_v.weight",
                "self_attn.o_proj.weight": "attn_out.weight",
                "mlp.gate_proj.weight": "ffn_gate.weight",
                "mlp.up_proj.weight": "ffn_up.weight",
                "mlp.down_proj.weight": "ffn_down.weight",
            }
            if tail in tail_map:
                return f"expert.blk.{layer}.{tail_map[tail]}"
        return None

    return None


def load_norm_stats(source_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Reads LeRobot preprocessor/postprocessor safetensors normalization stats."""
    norm_map = cfg.get("normalization_mapping") or {}
    state_mode = str(norm_map.get("STATE", "MEAN_STD")).upper()
    action_mode = str(norm_map.get("ACTION", "MEAN_STD")).upper()
    eps = 1.0e-8

    pre_json = source_dir / "policy_preprocessor.json"
    pre_st_path: Optional[Path] = None
    if pre_json.is_file():
        pre_cfg = json.loads(pre_json.read_text(encoding="utf-8"))
        for step in pre_cfg.get("steps", []):
            if step.get("registry_name") == "normalizer_processor":
                eps = float((step.get("config") or {}).get("eps", eps))
                sf = step.get("state_file")
                if sf and (source_dir / sf).is_file():
                    pre_st_path = source_dir / sf
                nm = (step.get("config") or {}).get("norm_map") or {}
                if "STATE" in nm:
                    state_mode = str(nm["STATE"]).upper()
                if "ACTION" in nm:
                    action_mode = str(nm["ACTION"]).upper()

    stats: Dict[str, Any] = {
        "state_mode": state_mode,
        "action_mode": action_mode,
        "eps": eps,
        "arrays": {},
    }
    if pre_st_path is not None:
        st = SafetensorsMmap(pre_st_path)
        try:
            for src_key, dst_key in (
                ("observation.state.mean", "state.mean"),
                ("observation.state.std", "state.std"),
                ("observation.state.q01", "state.q01"),
                ("observation.state.q99", "state.q99"),
                ("action.mean", "action.mean"),
                ("action.std", "action.std"),
                ("action.q01", "action.q01"),
                ("action.q99", "action.q99"),
            ):
                if st.has(src_key):
                    stats["arrays"][dst_key] = st.get_f32(src_key).reshape(-1).tolist()
        finally:
            st.close()
    return stats


def is_f32_tensor(gguf_name: str) -> bool:
    if gguf_name.endswith(".bias"):
        return True
    if ".ln1." in gguf_name or ".ln2." in gguf_name or ".post_ln." in gguf_name:
        return True
    if gguf_name.endswith("_norm.weight"):
        return True
    if "adarms" in gguf_name or "time_mlp" in gguf_name:
        return True
    return False


def is_gemma_plus_one_norm(gguf_name: str) -> bool:
    return (
        gguf_name.startswith("vlm.") or gguf_name.startswith("expert.")
    ) and gguf_name.endswith("_norm.weight")


def add_metadata(
    writer: gguf.GGUFWriter,
    model_name: str,
    cfg: Dict[str, Any],
    reader: SafetensorsMmap,
    root_prefix: str,
    norm_stats: Dict[str, Any],
) -> int:
    pge = root_prefix + "paligemma_with_expert."
    keys = reader.keys()

    vision_layers = len({
        int(k.split(".encoder.layers.")[1].split(".")[0])
        for k in keys
        if ".encoder.layers." in k
    })
    vlm_layers = len({
        int(k.split(".language_model.layers.")[1].split(".")[0])
        for k in keys
        if ".language_model.layers." in k
    })
    expert_layers = len({
        int(k.split(".gemma_expert.model.layers.")[1].split(".")[0])
        for k in keys
        if ".gemma_expert.model.layers." in k
    })

    patch_shape = reader.shape(
        pge + "paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight"
    )
    pos_shape = reader.shape(
        pge + "paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight"
    )
    v_fc1_shape = reader.shape(
        pge + "paligemma.model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight"
    )
    mm_shape = reader.shape(
        pge + "paligemma.model.multi_modal_projector.linear.weight"
    )

    emb_shape = reader.shape(pge + "paligemma.model.language_model.embed_tokens.weight")
    vlm_q_shape = reader.shape(
        pge + "paligemma.model.language_model.layers.0.self_attn.q_proj.weight"
    )
    vlm_k_shape = reader.shape(
        pge + "paligemma.model.language_model.layers.0.self_attn.k_proj.weight"
    )
    vlm_gate_shape = reader.shape(
        pge + "paligemma.model.language_model.layers.0.mlp.gate_proj.weight"
    )

    ex_q_shape = reader.shape(pge + "gemma_expert.model.layers.0.self_attn.q_proj.weight")
    ex_k_shape = reader.shape(pge + "gemma_expert.model.layers.0.self_attn.k_proj.weight")
    ex_gate_shape = reader.shape(pge + "gemma_expert.model.layers.0.mlp.gate_proj.weight")
    action_in_shape = reader.shape(root_prefix + "action_in_proj.weight")

    vision_width = patch_shape[0]
    patch_size = patch_shape[2]
    num_positions = pos_shape[0]
    grid_side = int(round(num_positions ** 0.5))
    image_size = grid_side * patch_size
    vision_heads = 16
    vision_head_dim = vision_width // vision_heads

    vocab_size = emb_shape[0]
    vlm_width = emb_shape[1]
    vlm_head_dim = 256
    vlm_heads = vlm_q_shape[0] // vlm_head_dim
    vlm_kv_heads = vlm_k_shape[0] // vlm_head_dim

    expert_width = ex_q_shape[1]
    expert_head_dim = 256
    expert_heads = ex_q_shape[0] // expert_head_dim
    expert_kv_heads = ex_k_shape[0] // expert_head_dim

    has_adarms = reader.has(pge + "gemma_expert.model.layers.0.input_layernorm.dense.weight")
    has_state_proj = reader.has(root_prefix + "state_proj.weight")
    state_in_prompt = not has_state_proj

    input_features = cfg.get("input_features") or {}
    output_features = cfg.get("output_features") or {}
    state_eff_dim = int(((input_features.get("observation.state") or {}).get("shape") or [8])[0])
    action_eff_dim = int(((output_features.get("action") or {}).get("shape") or [7])[0])

    variant = str(cfg.get("type", "pi05"))
    writer.add_string("general.name", model_name)
    writer.add_string(f"{ARCH}.variant", variant)
    writer.add_bool(f"{ARCH}.use_adarms", has_adarms)
    writer.add_bool(f"{ARCH}.state_in_prompt", state_in_prompt)

    # VLM metadata.
    writer.add_uint32(f"{ARCH}.vlm.embedding_length", vlm_width)
    writer.add_uint32(f"{ARCH}.vlm.block_count", vlm_layers)
    writer.add_uint32(f"{ARCH}.vlm.feed_forward_length", vlm_gate_shape[0])
    writer.add_uint32(f"{ARCH}.vlm.attention.head_count", vlm_heads)
    writer.add_uint32(f"{ARCH}.vlm.attention.head_count_kv", vlm_kv_heads)
    writer.add_uint32(f"{ARCH}.vlm.attention.key_length", vlm_head_dim)
    writer.add_uint32(f"{ARCH}.vlm.attention.value_length", vlm_head_dim)
    writer.add_float32(f"{ARCH}.vlm.attention.layer_norm_rms_epsilon", 1.0e-6)
    writer.add_float32(f"{ARCH}.vlm.rope.freq_base", 10000.0)
    writer.add_uint32(f"{ARCH}.vlm.vocab_size", vocab_size)

    # Action Expert metadata.
    writer.add_uint32(f"{ARCH}.expert.embedding_length", expert_width)
    writer.add_uint32(f"{ARCH}.expert.block_count", expert_layers)
    writer.add_uint32(f"{ARCH}.expert.feed_forward_length", ex_gate_shape[0])
    writer.add_uint32(f"{ARCH}.expert.attention.head_count", expert_heads)
    writer.add_uint32(f"{ARCH}.expert.attention.head_count_kv", expert_kv_heads)
    writer.add_uint32(f"{ARCH}.expert.attention.key_length", expert_head_dim)
    writer.add_uint32(f"{ARCH}.expert.attention.value_length", expert_head_dim)
    writer.add_float32(f"{ARCH}.expert.attention.layer_norm_rms_epsilon", 1.0e-6)
    writer.add_float32(f"{ARCH}.expert.rope.freq_base", 10000.0)

    # Vision metadata.
    writer.add_uint32(f"{ARCH}.vision.embedding_length", vision_width)
    writer.add_uint32(f"{ARCH}.vision.block_count", vision_layers)
    writer.add_uint32(f"{ARCH}.vision.feed_forward_length", v_fc1_shape[0])
    writer.add_uint32(f"{ARCH}.vision.attention.head_count", vision_heads)
    writer.add_uint32(f"{ARCH}.vision.attention.key_length", vision_head_dim)
    writer.add_uint32(f"{ARCH}.vision.patch_size", patch_size)
    writer.add_uint32(f"{ARCH}.vision.image_size", image_size)
    writer.add_uint32(f"{ARCH}.vision.num_positions", num_positions)
    writer.add_uint32(f"{ARCH}.vision.projection_dim", mm_shape[0])
    writer.add_float32(f"{ARCH}.vision.attention.layer_norm_epsilon", 1.0e-6)

    # Action / Flow-Matching metadata.
    writer.add_uint32(f"{ARCH}.action_dim", int(cfg.get("max_action_dim", action_in_shape[1])))
    writer.add_uint32(f"{ARCH}.action_horizon", int(cfg.get("chunk_size", 50)))
    writer.add_uint32(f"{ARCH}.n_action_steps", int(cfg.get("n_action_steps", 10)))
    writer.add_uint32(f"{ARCH}.max_state_dim", int(cfg.get("max_state_dim", 32)))
    writer.add_uint32(f"{ARCH}.state_effective_dim", state_eff_dim)
    writer.add_uint32(f"{ARCH}.action_effective_dim", action_eff_dim)
    writer.add_uint32(f"{ARCH}.num_inference_steps", int(cfg.get("num_inference_steps", 10)))
    writer.add_uint32(f"{ARCH}.tokenizer_max_length", int(cfg.get("tokenizer_max_length", 200)))
    writer.add_float32(f"{ARCH}.min_period", float(cfg.get("min_period", 0.004)))
    writer.add_float32(f"{ARCH}.max_period", float(cfg.get("max_period", 4.0)))

    # Normalization statistics metadata.
    writer.add_string(f"{ARCH}.state_norm_mode", norm_stats["state_mode"])
    writer.add_string(f"{ARCH}.action_norm_mode", norm_stats["action_mode"])
    writer.add_float32(f"{ARCH}.norm_eps", float(norm_stats["eps"]))
    for stat_name, values in norm_stats["arrays"].items():
        writer.add_array(f"{ARCH}.{stat_name}", [float(v) for v in values])

    return vocab_size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--out-name", type=str, default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--name", type=str, default="pi05-libero")
    parser.add_argument("--tokenizer", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    src_dir = args.src_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name

    cfg_path = src_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    norm_stats = load_norm_stats(src_dir, cfg)
    tok_path = resolve_tokenizer_json(src_dir, args.tokenizer, out_dir)

    reader = SafetensorsMmap(src_dir / "model.safetensors")
    try:
        keys = reader.keys()
        root_prefix = detect_prefix(keys)
        writer = gguf.GGUFWriter(str(out_path), ARCH)
        vocab_size = add_metadata(writer, args.name, cfg, reader, root_prefix, norm_stats)
        add_tokenizer_metadata(writer, tok_path, vocab_size)

        exported = 0
        skipped = 0
        for key in sorted(keys):
            gguf_name = map_tensor_name(key, root_prefix)
            if gguf_name is None:
                skipped += 1
                continue

            if gguf_name == "vision.patch_embd.weight":
                # Transpose SigLIP conv weight [out, C=3, kH=14, kW=14] -> HWC [out, kH*kW*C]
                # to match HwcPatchPreprocess without runtime permutation.
                w_f32 = reader.get_f32(key)
                if w_f32.ndim == 4:
                    w_hwc = np.ascontiguousarray(
                        np.transpose(w_f32, (0, 2, 3, 1)).reshape(w_f32.shape[0], -1)
                    )
                else:
                    w_hwc = w_f32
                add_raw_bf16(writer, gguf_name, f32_to_bf16_u16(w_hwc))
            elif is_gemma_plus_one_norm(gguf_name):
                w_f32 = reader.get_f32(key) + 1.0
                writer.add_tensor(gguf_name, np.ascontiguousarray(w_f32, dtype=np.float32))
            elif is_f32_tensor(gguf_name):
                w_f32 = reader.get_f32(key)
                writer.add_tensor(gguf_name, np.ascontiguousarray(w_f32, dtype=np.float32))
            else:
                add_raw_bf16(writer, gguf_name, reader.get_bf16_u16(key))
            exported += 1

        print(f"Writing {exported} tensors (skipped {skipped}) to {out_path} ...")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    finally:
        reader.close()

    size_gib = out_path.stat().st_size / (1024 ** 3)
    print(f"[OK] Exported {exported} tensors to {out_path} ({size_gib:.2f} GiB) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
