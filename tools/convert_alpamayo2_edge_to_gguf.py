#!/usr/bin/env python3
"""Export NVIDIA Alpamayo2-Edge HuggingFace checkpoints to Omni-Runtime GGUF.

Runs offline in the MultimodalModels uv environment (only numpy + gguf + stdlib;
no PyTorch required) and writes a single self-contained BF16 GGUF containing:
  - SigLIP2 vision encoder (27 layers) + 2x2 spatial-merge projector
  - Cosmos3-Edge VLM language backbone (28 layers, ReLU^2 MLP, interleaved M-RoPE)
  - Flow-matching action expert (28 layers, PerWaypointActionInProjV2, action_out_proj)
  - Full action-space, trajectory-tokenizer, and GPT-2 byte-level BPE tokenizer metadata
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import struct
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import gguf
import numpy as np


DEFAULT_MODEL_PATH = Path(
    "/home/wangyh/workspace/MultimodalModels/VLA/Alpamayo/Alpamayo2-Edge"
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "model" / "Alpamayo2-Edge"
DEFAULT_OUTPUT_NAME = "Alpamayo2-Edge-BF16.gguf"

GGUF_TYPE_BF16 = gguf.GGMLQuantizationType.BF16


class SafetensorsReader:
    """Zero-copy mmap reader for safetensors supporting BF16 and F32."""

    def __init__(self, source_dir: Path, weight_map: Dict[str, str]) -> None:
        self._source_dir = source_dir
        self._weight_map = weight_map
        self._files: Dict[str, Tuple[object, mmap.mmap, dict, int]] = {}

    def _open_shard(self, shard: str) -> Tuple[mmap.mmap, dict, int]:
        if shard not in self._files:
            path = self._source_dir / shard
            if not path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {path}")
            handle = open(path, "rb")
            mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            header_len = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + header_len])
            data_offset = 8 + header_len
            self._files[shard] = (handle, mm, header, data_offset)
        _, mm, header, data_offset = self._files[shard]
        return mm, header, data_offset

    def get_bf16_u16(self, name: str) -> np.ndarray:
        shard = self._weight_map[name]
        mm, header, data_offset = self._open_shard(shard)
        meta = header[name]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(mm)[data_offset + start : data_offset + end]
        if dtype == "BF16":
            return np.ascontiguousarray(np.frombuffer(buf, dtype=np.uint16).reshape(shape))
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape)
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            rounding = 0x7FFF + ((u32 >> 16) & 1)
            return ((u32 + rounding) >> 16).astype(np.uint16)
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")

    def close(self) -> None:
        for handle, mm, _, _ in self._files.values():
            mm.close()
            handle.close()
        self._files.clear()


def add_raw_bf16(writer: gguf.GGUFWriter, name: str, arr_u16: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(arr_u16)
    raw = contiguous.view(np.uint8).view(np.int8)
    writer.add_tensor(name, raw, raw_shape=contiguous.shape, raw_dtype=GGUF_TYPE_BF16)


def add_tokenizer_metadata(writer: gguf.GGUFWriter, source: Path, vocab_size: int) -> None:
    tok_path = source / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json: {tok_path}")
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
        token_types[int(token_id)] = int(gguf.TokenType.NORMAL)

    # Mark all added tokens (including <think>, </think>, <|im_start|>, <|image_pad|>,
    # <|traj_*|>, and discrete trajectory bins) as control/user-defined so BPE never splits them.
    for entry in added_tokens:
        tid = int(entry["id"])
        content = str(entry["content"])
        is_special = bool(entry.get("special", False))
        vocabulary[tid] = content
        token_types[tid] = (
            int(gguf.TokenType.CONTROL)
            if is_special
            else int(gguf.TokenType.USER_DEFINED)
        )

    for tid in range(len(vocab_map), total_vocab):
        if vocabulary[tid].startswith("<|unused_"):
            token_types[tid] = int(gguf.TokenType.UNUSED)

    raw_merges = model.get("merges", [])
    merges: List[str] = []
    for merge in raw_merges:
        if isinstance(merge, list) and len(merge) == 2:
            merges.append(f"{merge[0]} {merge[1]}")
        elif isinstance(merge, str):
            merges.append(merge)
        else:
            raise ValueError(f"Unsupported BPE merge format: {merge!r}")

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(vocabulary)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(11)
    writer.add_pad_token_id(0)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    chat_template_path = source / "chat_template.jinja"
    if chat_template_path.is_file():
        writer.add_chat_template(chat_template_path.read_text(encoding="utf-8"))


def add_model_metadata(writer: gguf.GGUFWriter, config: dict, source: Path) -> None:
    vlm = config["vlm_config"]
    text = vlm["text_config"]
    vision = vlm["vision_config"]
    expert = config["expert_config"]
    expert_llm = expert["llm_config"]
    action_in = expert["action_in_proj_cfg"]
    action_space = expert["action_space_cfg"]
    diffusion = expert["diffusion_cfg"]
    traj_ids = config["traj_ids"]

    writer.add_name(source.name)
    writer.add_string("alpamayo.variant", str(config.get("model_type", "alpamayo2_edge")))
    writer.add_string("alpamayo.vlm_class", str(config.get("vlm_class", "")))
    writer.add_string("alpamayo.text.hidden_act", str(text.get("hidden_act", "relu2")))
    writer.add_string("alpamayo.expert.hidden_act", str(expert_llm.get("hidden_act", "relu2")))
    writer.add_string("alpamayo.vision.hidden_act", str(vision.get("hidden_act", "gelu_pytorch_tanh")))
    writer.add_string("alpamayo.diffusion.int_method", str(diffusion.get("int_method", "euler")))
    writer.add_bool(
        "alpamayo.action_space.use_course_heading",
        "Course" in str(action_space.get("_target_", "")),
    )
    writer.add_bool("alpamayo.include_camera_ids", bool(config.get("include_camera_ids", True)))

    # Language backbone metadata
    lang_u32 = {
        "context_length": text["max_position_embeddings"],
        "block_count": text["num_hidden_layers"],
        "embedding_length": text["hidden_size"],
        "feed_forward_length": text["intermediate_size"],
        "vocab_size": text["vocab_size"],
        "attention.head_count": text["num_attention_heads"],
        "attention.head_count_kv": text["num_key_value_heads"],
        "attention.key_length": text["head_dim"],
        "attention.value_length": text["head_dim"],
        "bos_token_id": text["bos_token_id"],
        "eos_token_id": text["eos_token_id"],
        "pad_token_id": text["pad_token_id"],
        "image_token_id": vlm["image_token_id"],
        "video_token_id": vlm["video_token_id"],
        "vision_start_token_id": vlm["vision_start_token_id"],
        "vision_end_token_id": vlm["vision_end_token_id"],
    }
    for key, value in lang_u32.items():
        writer.add_uint32(f"alpamayo.{key}", int(value))
    writer.add_float32("alpamayo.attention.layer_norm_rms_epsilon", float(text["rms_norm_eps"]))
    writer.add_float32("alpamayo.rope.freq_base", float(text["rope_parameters"]["rope_theta"]))
    writer.add_array(
        "alpamayo.rope.dimension_sections",
        [int(v) for v in text["rope_parameters"]["mrope_section"]],
    )

    # Vision encoder & projector metadata
    pos_grid_size = math.isqrt(int(vision["num_patches"]))
    vision_u32 = {
        "block_count": vision["num_hidden_layers"],
        "embedding_length": vision["hidden_size"],
        "feed_forward_length": vision["intermediate_size"],
        "attention.head_count": vision["num_attention_heads"],
        "attention.key_length": int(vision["hidden_size"]) // int(vision["num_attention_heads"]),
        "patch_size": vision["patch_size"],
        "num_patches": vision["num_patches"],
        "position_grid_size": pos_grid_size,
        "spatial_merge_size": vision["spatial_merge_size"],
        "projector_hidden_size": vlm["projector_hidden_size"],
        "projection_dim": text["hidden_size"],
        "min_pixels": config.get("min_pixels", 163840),
        "max_pixels": config.get("max_pixels", 196608),
    }
    for key, value in vision_u32.items():
        writer.add_uint32(f"alpamayo.vision.{key}", int(value))
    writer.add_float32(
        "alpamayo.vision.attention.layer_norm_epsilon", float(vision["layer_norm_eps"])
    )

    # Expert metadata
    expert_u32 = {
        "block_count": expert_llm["num_hidden_layers"],
        "embedding_length": expert_llm["hidden_size"],
        "feed_forward_length": expert_llm["intermediate_size"],
        "attention.head_count": expert_llm["num_attention_heads"],
        "attention.head_count_kv": expert_llm["num_key_value_heads"],
        "attention.key_length": expert_llm["head_dim"],
        "attention.value_length": expert_llm["head_dim"],
        "action_in.hidden_size": action_in["hidden_size"],
        "action_in.num_enc_layers": action_in["num_enc_layers"],
        "action_in.num_fourier_feats": action_in["num_fourier_feats"],
        "diffusion.num_inference_steps": int(diffusion.get("num_inference_steps", 10)),
    }
    for key, value in expert_u32.items():
        writer.add_uint32(f"alpamayo.expert.{key}", int(value))
    writer.add_float32(
        "alpamayo.expert.attention.layer_norm_rms_epsilon", float(expert_llm["rms_norm_eps"])
    )
    writer.add_float32(
        "alpamayo.expert.rope.freq_base", float(expert_llm["rope_parameters"]["rope_theta"])
    )
    writer.add_float32("alpamayo.expert.action_in.max_freq", float(action_in["max_freq"]))
    writer.add_bool(
        "alpamayo.expert.non_causal_attention",
        bool(expert.get("expert_non_causal_attention", True)),
    )

    # Action space & trajectory tokenizer metadata
    writer.add_uint32("alpamayo.action_space.n_waypoints", int(action_space["n_waypoints"]))
    writer.add_uint32("alpamayo.action_space.action_dim", 2)
    writer.add_float32("alpamayo.action_space.dt", float(action_space["dt"]))
    writer.add_float32("alpamayo.action_space.accel_mean", float(action_space["accel_mean"]))
    writer.add_float32("alpamayo.action_space.accel_std", float(action_space["accel_std"]))
    writer.add_float32(
        "alpamayo.action_space.accel_min", float(action_space["accel_bounds"][0])
    )
    writer.add_float32(
        "alpamayo.action_space.accel_max", float(action_space["accel_bounds"][1])
    )
    writer.add_float32(
        "alpamayo.action_space.curvature_mean", float(action_space["curvature_mean"])
    )
    writer.add_float32(
        "alpamayo.action_space.curvature_std", float(action_space["curvature_std"])
    )
    writer.add_float32(
        "alpamayo.action_space.curvature_min", float(action_space["curvature_bounds"][0])
    )
    writer.add_float32(
        "alpamayo.action_space.curvature_max", float(action_space["curvature_bounds"][1])
    )
    writer.add_float32(
        "alpamayo.action_space.slip_gradient", float(action_space.get("slip_gradient", 0.0))
    )
    writer.add_float32("alpamayo.action_space.v_lambda", float(action_space["v_lambda"]))
    writer.add_float32("alpamayo.action_space.v_ridge", float(action_space["v_ridge"]))
    writer.add_float32(
        "alpamayo.action_space.theta_lambda", float(action_space["theta_lambda"])
    )
    writer.add_float32(
        "alpamayo.action_space.theta_ridge", float(action_space["theta_ridge"])
    )

    # Trajectory token IDs
    traj_u32 = {
        "history_id0": traj_ids["history_id0"],
        "history_vocab_size": config["history_vocab_size"],
        "future_id0": traj_ids["future_id0"],
        "future_vocab_size": config["future_vocab_size"],
        "history_start": traj_ids["history_start"],
        "history_end": traj_ids["history_end"],
        "history_pad": traj_ids["history_pad"],
        "future_start": traj_ids["future_start"],
        "future_end": traj_ids["future_end"],
        "future_pad": traj_ids["future_pad"],
        "tokens_per_history_traj": config["tokens_per_history_traj"],
        "tokens_per_future_traj": config["tokens_per_future_traj"],
    }
    for key, value in traj_u32.items():
        writer.add_uint32(f"alpamayo.traj.{key}", int(value))

    add_tokenizer_metadata(writer, source, int(text["vocab_size"]))


def build_tensor_mapping(config: dict) -> List[Tuple[str, str]]:
    """Return ordered list of (gguf_name, hf_name) pairs covering all checkpoint tensors."""
    vlm = config["vlm_config"]
    vision_layers = int(vlm["vision_config"]["num_hidden_layers"])
    text_layers = int(vlm["text_config"]["num_hidden_layers"])
    expert_layers = int(config["expert_config"]["llm_config"]["num_hidden_layers"])
    num_enc_layers = int(config["expert_config"]["action_in_proj_cfg"]["num_enc_layers"])

    pairs: List[Tuple[str, str]] = [
        # Vision embeddings
        ("v.patch_embd.weight", "vlm.model.visual.embeddings.patch_embedding.weight"),
        ("v.patch_embd.bias", "vlm.model.visual.embeddings.patch_embedding.bias"),
        ("v.position_embd.weight", "vlm.model.visual.embeddings.position_embedding.weight"),
    ]

    # Vision encoder layers
    for i in range(vision_layers):
        hf = f"vlm.model.visual.encoder.layers.{i}"
        gg = f"v.blk.{i}"
        pairs.extend(
            [
                (f"{gg}.ln1.weight", f"{hf}.layer_norm1.weight"),
                (f"{gg}.ln1.bias", f"{hf}.layer_norm1.bias"),
                (f"{gg}.attn_q.weight", f"{hf}.self_attn.q_proj.weight"),
                (f"{gg}.attn_q.bias", f"{hf}.self_attn.q_proj.bias"),
                (f"{gg}.attn_k.weight", f"{hf}.self_attn.k_proj.weight"),
                (f"{gg}.attn_k.bias", f"{hf}.self_attn.k_proj.bias"),
                (f"{gg}.attn_v.weight", f"{hf}.self_attn.v_proj.weight"),
                (f"{gg}.attn_v.bias", f"{hf}.self_attn.v_proj.bias"),
                (f"{gg}.attn_out.weight", f"{hf}.self_attn.out_proj.weight"),
                (f"{gg}.attn_out.bias", f"{hf}.self_attn.out_proj.bias"),
                (f"{gg}.ln2.weight", f"{hf}.layer_norm2.weight"),
                (f"{gg}.ln2.bias", f"{hf}.layer_norm2.bias"),
                (f"{gg}.ffn_up.weight", f"{hf}.mlp.fc1.weight"),
                (f"{gg}.ffn_up.bias", f"{hf}.mlp.fc1.bias"),
                (f"{gg}.ffn_down.weight", f"{hf}.mlp.fc2.weight"),
                (f"{gg}.ffn_down.bias", f"{hf}.mlp.fc2.bias"),
            ]
        )

    # Vision post-norm & multimodal projector
    pairs.extend(
        [
            ("v.post_ln.weight", "vlm.model.visual.post_layernorm.weight"),
            ("v.post_ln.bias", "vlm.model.visual.post_layernorm.bias"),
            ("mm.norm.weight", "vlm.model.projector.norm.weight"),
            ("mm.norm.bias", "vlm.model.projector.norm.bias"),
            ("mm.0.weight", "vlm.model.projector.linear_fc1.weight"),
            ("mm.0.bias", "vlm.model.projector.linear_fc1.bias"),
            ("mm.2.weight", "vlm.model.projector.linear_fc2.weight"),
            ("mm.2.bias", "vlm.model.projector.linear_fc2.bias"),
        ]
    )

    # Language model backbone
    pairs.append(("token_embd.weight", "vlm.model.language_model.embed_tokens.weight"))
    for i in range(text_layers):
        hf = f"vlm.model.language_model.layers.{i}"
        gg = f"blk.{i}"
        pairs.extend(
            [
                (f"{gg}.attn_norm.weight", f"{hf}.input_layernorm.weight"),
                (f"{gg}.attn_q.weight", f"{hf}.self_attn.q_proj.weight"),
                (f"{gg}.attn_k.weight", f"{hf}.self_attn.k_proj.weight"),
                (f"{gg}.attn_v.weight", f"{hf}.self_attn.v_proj.weight"),
                (f"{gg}.attn_output.weight", f"{hf}.self_attn.o_proj.weight"),
                (f"{gg}.ffn_norm.weight", f"{hf}.post_attention_layernorm.weight"),
                (f"{gg}.ffn_up.weight", f"{hf}.mlp.fc1.weight"),
                (f"{gg}.ffn_down.weight", f"{hf}.mlp.fc2.weight"),
            ]
        )
    pairs.extend(
        [
            ("output_norm.weight", "vlm.model.language_model.norm.weight"),
            ("output.weight", "vlm.lm_head.weight"),
        ]
    )

    # Action expert input projection (MLPEncoder trunk + final LayerNorm)
    # Trunk layout: [Linear(0), SiLU(1), RMSNorm(2), Linear(3), SiLU(4), ..., RMSNorm(3*k-1), Linear(3*k)]
    pairs.extend(
        [
            ("expert.in.0.weight", "expert.action_in_proj.encoder.trunk.0.weight"),
            ("expert.in.0.bias", "expert.action_in_proj.encoder.trunk.0.bias"),
        ]
    )
    trunk_idx = 2
    for layer_idx in range(num_enc_layers):
        pairs.append(
            (
                f"expert.in.{trunk_idx}.weight",
                f"expert.action_in_proj.encoder.trunk.{trunk_idx}.weight",
            )
        )
        pairs.append(
            (
                f"expert.in.{trunk_idx + 1}.weight",
                f"expert.action_in_proj.encoder.trunk.{trunk_idx + 1}.weight",
            )
        )
        pairs.append(
            (
                f"expert.in.{trunk_idx + 1}.bias",
                f"expert.action_in_proj.encoder.trunk.{trunk_idx + 1}.bias",
            )
        )
        trunk_idx += 3 if layer_idx < num_enc_layers - 1 else 2
    pairs.extend(
        [
            ("expert.in.norm.weight", "expert.action_in_proj.norm.weight"),
            ("expert.in.norm.bias", "expert.action_in_proj.norm.bias"),
        ]
    )

    # Action expert transformer layers
    for i in range(expert_layers):
        hf = f"expert.expert.layers.{i}"
        gg = f"expert.blk.{i}"
        pairs.extend(
            [
                (f"{gg}.attn_norm.weight", f"{hf}.input_layernorm.weight"),
                (f"{gg}.attn_q.weight", f"{hf}.self_attn.q_proj.weight"),
                (f"{gg}.attn_k.weight", f"{hf}.self_attn.k_proj.weight"),
                (f"{gg}.attn_v.weight", f"{hf}.self_attn.v_proj.weight"),
                (f"{gg}.attn_output.weight", f"{hf}.self_attn.o_proj.weight"),
                (f"{gg}.ffn_norm.weight", f"{hf}.post_attention_layernorm.weight"),
                (f"{gg}.ffn_up.weight", f"{hf}.mlp.fc1.weight"),
                (f"{gg}.ffn_down.weight", f"{hf}.mlp.fc2.weight"),
            ]
        )
    pairs.extend(
        [
            ("expert.output_norm.weight", "expert.expert.norm.weight"),
            ("expert.out.weight", "expert.action_out_proj.weight"),
            ("expert.out.bias", "expert.action_out_proj.bias"),
        ]
    )
    return pairs


def convert(source: Path, output_dir: Path, output_name: str) -> Path:
    t0 = time.monotonic()
    config_path = source / "config.json"
    index_path = source / "model.safetensors.index.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json: {config_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json: {index_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    pairs = build_tensor_mapping(config)

    mapped_hf: Set[str] = {hf for _, hf in pairs}
    missing = mapped_hf - set(weight_map.keys())
    unmapped = set(weight_map.keys()) - mapped_hf
    if missing:
        raise KeyError(f"Missing expected tensors in checkpoint: {sorted(missing)[:10]}")
    if unmapped:
        raise KeyError(f"Unmapped tensors in checkpoint: {sorted(unmapped)[:10]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / output_name

    reader = SafetensorsReader(source, weight_map)
    try:
        writer = gguf.GGUFWriter(out_path, "alpamayo", use_temp_file=True)
        add_model_metadata(writer, config, source)
        for gguf_name, hf_name in pairs:
            add_raw_bf16(writer, gguf_name, reader.get_bf16_u16(hf_name))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
    finally:
        reader.close()

    elapsed = time.monotonic() - t0
    size_gb = out_path.stat().st_size / (1024**3)
    print(
        f"[OK] Exported {len(pairs)} BF16 tensors to {out_path} "
        f"({size_gb:.2f} GiB) in {elapsed:.1f}s"
    )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the HuggingFace Alpamayo2-Edge checkpoint directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for the exported GGUF file.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=DEFAULT_OUTPUT_NAME,
        help="Output GGUF filename.",
    )
    args = parser.parse_args()
    convert(args.source, args.output_dir, args.output_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
