#!/usr/bin/env python3
"""Export RadixArk/Qwen4-35B-A3B-NVFP4 HuggingFace checkpoints to Omni-Runtime GGUF.

Preserves:
- BF16 weights for embeddings, HyperConnection, GDN linear attention, QSA full attention,
  QSA indexer, MoE router, shared expert, PLE projections, and lm_head.
- Lossless NVFP4 (GGUF type 40, 36-byte blocks of 64 values: 4 E4M3 scales + 32 packed E2M1)
  packed into 3D per-layer expert tensors [in, out, num_experts] with per-expert F32 scales.
- Lossless FP8 E4M3FN (GGUF type 43) for the 20B PLE n-gram embedding table merged across
  all 128 checkpoint shards into a single contiguous tensor.
- F32 for norms (with Gemma +1.0 pre-applied except linear_attn.norm), conv1d, A_log, dt_bias,
  and vision encoder weights (mmproj).
- GPT-2 byte-level BPE tokenizer reconstructed from tiktoken.model + tokenizer_config.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gguf
import numpy as np


DEFAULT_MODEL_PATH = Path(
    "/home/wangyh/workspace/MultimodalModels/QwenModels/RadixArk/Qwen4-35B-A3B-NVFP4"
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "model" / "qwen4-35b-A3B-nvfp4"

GGUF_TYPE_F32 = gguf.GGMLQuantizationType.F32
GGUF_TYPE_BF16 = gguf.GGMLQuantizationType.BF16
GGUF_TYPE_I64 = gguf.GGMLQuantizationType.I64
GGUF_TYPE_NVFP4 = 40  # Omni-Runtime / ggml NVFP4: 64 values per 36-byte block
GGUF_TYPE_FP8_E4M3 = 43  # Omni-Runtime GGUF E4M3FN extension

# GGUF_TYPE_NVFP4 stores 64 values per 36-byte block:
#   bytes [0..3]: 4 x FP8 E4M3 scales (1 per 16 elements)
#   bytes [4..35]: 4 sub-blocks of 8 bytes each; byte j holds element j in low nibble
#                  and element (j + 8) in high nibble.
# ModelOpt safetensors stores 2 adjacent elements per uint8 byte:
#   byte k holds element (2*k) in low nibble and element (2*k + 1) in high nibble.


class SafetensorsReader:
    """Zero-copy mmap reader for safetensors supporting BF16, F8_E4M3, F32, I64, U8."""

    def __init__(self, source_dir: Path, weight_map: Dict[str, str]) -> None:
        self._source_dir = source_dir
        self._weight_map = weight_map
        self._files: Dict[str, Tuple[object, mmap.mmap, dict, int]] = {}

    def _open_shard(self, shard: str) -> Tuple[mmap.mmap, dict, int]:
        if shard not in self._files:
            path = self._source_dir / shard
            if not path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {path}")
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            header_len = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + header_len])
            data_offset = 8 + header_len
            self._files[shard] = (f, mm, header, data_offset)
        _, mm, header, data_offset = self._files[shard]
        return mm, header, data_offset

    def get_meta(self, name: str) -> dict:
        shard = self._weight_map[name]
        _, header, _ = self._open_shard(shard)
        return header[name]

    def get_raw_view(self, name: str) -> Tuple[np.ndarray, str, List[int]]:
        """Return a numpy uint8/uint16/float32/int64 view without copying."""
        shard = self._weight_map[name]
        mm, header, data_offset = self._open_shard(shard)
        meta = header[name]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(mm)[data_offset + start : data_offset + end]
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape)
        elif dtype == "I64":
            arr = np.frombuffer(buf, dtype=np.int64).reshape(shape)
        elif dtype == "BF16":
            arr = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        elif dtype in ("U8", "F8_E4M3"):
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
        return arr, dtype, shape

    def get_f32(self, name: str) -> np.ndarray:
        arr, dtype, _ = self.get_raw_view(name)
        if dtype == "F32":
            return np.array(arr, dtype=np.float32, copy=True)
        if dtype == "BF16":
            u32 = arr.astype(np.uint32) << 16
            return u32.view(np.float32)
        raise ValueError(f"Cannot convert {dtype} to float32 for {name}")

    def get_bf16_u16(self, name: str) -> np.ndarray:
        arr, dtype, _ = self.get_raw_view(name)
        if dtype == "BF16":
            return np.ascontiguousarray(arr)
        if dtype == "F32":
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            rounding = 0x7FFF + ((u32 >> 16) & 1)
            return ((u32 + rounding) >> 16).astype(np.uint16)
        raise ValueError(f"Cannot convert {dtype} to bf16 for {name}")

    def close(self) -> None:
        for f, mm, _, _ in self._files.values():
            mm.close()
            f.close()
        self._files.clear()


def bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 byte-to-unicode mapping used by GGUF gpt2 BPE tokenizers."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_tiktoken_bpe(vocab_path: Path) -> Dict[bytes, int]:
    ranks: Dict[bytes, int] = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            token_b64, rank_str = line.split()
            ranks[base64.b64decode(token_b64)] = int(rank_str)
    return ranks


def reconstruct_bpe_merges(
    mergeable_ranks: Dict[bytes, int], byte_encoder: Dict[int, str]
) -> List[str]:
    """Reconstruct ordered GPT-2 BPE merge rules from tiktoken mergeable_ranks."""
    merges: List[str] = []
    # Sort tokens by rank so lower-rank sub-tokens are always known.
    sorted_tokens = sorted(mergeable_ranks.items(), key=lambda kv: kv[1])
    for token_bytes, rank in sorted_tokens:
        if len(token_bytes) <= 1:
            continue
        # Simulate BPE merging on raw bytes restricting to ranks < current rank.
        parts = [bytes([b]) for b in token_bytes]
        while len(parts) > 2:
            best_idx = -1
            best_rank = rank
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                r = mergeable_ranks.get(merged)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        if len(parts) == 2:
            left = "".join(byte_encoder[b] for b in parts[0])
            right = "".join(byte_encoder[b] for b in parts[1])
            merges.append(f"{left} {right}")
    return merges


def add_qwen4_tokenizer(
    writer: gguf.GGUFWriter, source: Path, vocab_size: int
) -> None:
    tiktoken_path = source / "tiktoken.model"
    tok_cfg = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    mergeable_ranks = load_tiktoken_bpe(tiktoken_path)
    byte_encoder = bytes_to_unicode()

    vocabulary = [f"<|reserved_token_{i}|>" for i in range(vocab_size)]
    types = [int(gguf.TokenType.CONTROL)] * vocab_size

    for token_bytes, rank in mergeable_ranks.items():
        vocabulary[rank] = "".join(byte_encoder[b] for b in token_bytes)
        types[rank] = int(gguf.TokenType.NORMAL)

    added_decoder = tok_cfg.get("added_tokens_decoder", {})
    special_by_name: Dict[str, int] = {}
    for id_str, info in added_decoder.items():
        tid = int(id_str)
        content = info["content"]
        vocabulary[tid] = content
        types[tid] = int(
            gguf.TokenType.CONTROL if info.get("special", True) else gguf.TokenType.USER_DEFINED
        )
        special_by_name[content] = tid

    merges = reconstruct_bpe_merges(mergeable_ranks, byte_encoder)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen35")
    writer.add_token_list(vocabulary)
    writer.add_token_types(types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(special_by_name["<|endoftext|>"])
    writer.add_eos_token_id(special_by_name["<|im_end|>"])
    writer.add_add_bos_token(False)


def reorder_heads(arr: np.ndarray, axis: int, key_heads: int, head_size: int) -> np.ndarray:
    """Reorder tiled V-heads from [key_heads, value_heads/key_heads, head_size] -> transposed."""
    shape = list(arr.shape)
    value_heads = shape[axis] // head_size
    expanded = (
        shape[:axis]
        + [key_heads, value_heads // key_heads, head_size]
        + shape[axis + 1 :]
    )
    return np.ascontiguousarray(
        arr.reshape(expanded).swapaxes(axis, axis + 1).reshape(shape)
    )


def repack_modelopt_nvfp4_to_gguf(weight_u8: np.ndarray, scale_f8_u8: np.ndarray) -> np.ndarray:
    """Repack ModelOpt NVFP4 [rows, cols//2] + scale [rows, cols//16] -> GGUF NVFP4 [rows, cols//64, 36].

    ModelOpt byte layout for 16 elements (8 bytes):
      byte k (k=0..7): low nibble = elem 2k, high nibble = elem 2k+1.
    GGUF NVFP4 sub-block layout for 16 elements (8 bytes):
      byte j (j=0..7): low nibble = elem j, high nibble = elem j+8.
    """
    rows, half_cols = weight_u8.shape
    cols = half_cols * 2
    if cols % 64 != 0:
        raise ValueError(f"NVFP4 inner dimension must be divisible by 64, got {cols}")
    if scale_f8_u8.shape != (rows, cols // 16):
        raise ValueError(
            f"NVFP4 scale shape mismatch: {scale_f8_u8.shape} vs {(rows, cols // 16)}"
        )

    blocks_per_row = cols // 64
    # Unpack ModelOpt nibbles: [rows, blocks_per_row, 4, 8] -> [rows, blocks_per_row, 4, 16]
    w_sub = weight_u8.reshape(rows, blocks_per_row, 4, 8)
    lo = w_sub & np.uint8(0x0F)
    hi = (w_sub >> np.uint8(4)) & np.uint8(0x0F)
    # Interleave to get elements [0..15] in order
    elems = np.empty((rows, blocks_per_row, 4, 16), dtype=np.uint8)
    elems[..., 0::2] = lo
    elems[..., 1::2] = hi
    # Repack into GGUF layout: byte j = elem[j] | (elem[j+8] << 4)
    repacked_qs = (elems[..., :8] | (elems[..., 8:] << np.uint8(4))).reshape(
        rows, blocks_per_row, 32
    )
    scales = scale_f8_u8.reshape(rows, blocks_per_row, 4)

    out = np.empty((rows, blocks_per_row, 36), dtype=np.uint8)
    out[..., :4] = scales
    out[..., 4:] = repacked_qs
    return out.reshape(rows, blocks_per_row * 36)


def add_raw_tensor(
    writer: gguf.GGUFWriter,
    name: str,
    raw_bytes_arr: np.ndarray,
    logical_shape: Tuple[int, ...],
    raw_dtype: int,
) -> None:
    """Register a tensor with explicit logical shape and raw ggml dtype id."""
    # Passing an int8 view bypasses gguf-py's uint8 quant_shape_from_byte_shape lookup
    # so custom/extension type ids (NVFP4=40, FP8_E4M3=43) keep their exact logical_shape.
    contiguous = np.ascontiguousarray(raw_bytes_arr)
    if contiguous.dtype == np.uint8:
        contiguous = contiguous.view(np.int8)
    writer.add_tensor(
        name,
        contiguous,
        raw_shape=logical_shape,
        raw_dtype=raw_dtype,
    )


def add_language_metadata(
    writer: gguf.GGUFWriter, config: dict, source: Path, ple_total_rows: int
) -> None:
    text = config["text_config"]
    writer.add_name(source.name)
    writer.add_string("omni.quantization", "nvfp4_experts_bf16_dense_fp8_ple")
    integers = {
        "context_length": text["max_position_embeddings"],
        "block_count": text["num_hidden_layers"],
        "embedding_length": text["hidden_size"],
        "expert_count": text["num_experts"],
        "expert_used_count": text["num_experts_per_tok"],
        "expert_feed_forward_length": text["moe_intermediate_size"],
        "expert_shared_feed_forward_length": text["shared_expert_intermediate_size"],
        "hc_count": text["hc_count"],
        "hc_lowrank": text["hc_lowrank"],
        "attention.head_count": text["num_attention_heads"],
        "attention.head_count_kv": text["num_key_value_heads"],
        "attention.key_length": text["head_dim"],
        "rope.dimension_count": int(text["head_dim"] * text["partial_rotary_factor"]),
        "ssm.conv_kernel": text["linear_conv_kernel_dim"],
        "ssm.state_size": text["linear_key_head_dim"],
        "ssm.group_count": text["linear_num_key_heads"],
        "ssm.time_step_rank": text["linear_num_value_heads"],
        "full_attention_interval": text["full_attention_interval"],
        "qsa.indexer_n_heads": text["indexer_n_heads"],
        "qsa.indexer_kv_heads": text["indexer_kv_heads"],
        "qsa.indexer_head_dim": text["indexer_head_dim"],
        "qsa.indexer_budget": text["indexer_budget"],
        "qsa.indexer_compress_ratio": text["indexer_compress_ratio"],
        "ple.embed_dim": text["ple_embed_dim"],
        "ple.ngram_size": text["ngram_size"],
        "ple.heads_per_ngram": text["heads_per_ngram"],
        "ple.conv_kernel": text["ple_conv_kernel_size"],
        "ple.vocab_size": ple_total_rows,
    }
    for key, value in integers.items():
        writer.add_uint32("qwen4." + key, int(value))
    writer.add_float32("qwen4.rope.freq_base", float(text["rope_parameters"]["rope_theta"]))
    writer.add_float32("qwen4.attention.layer_norm_rms_epsilon", float(text["rms_norm_eps"]))
    writer.add_array(
        "qwen4.rope.dimension_sections", text["rope_parameters"]["mrope_section"] + [0]
    )
    writer.add_array(
        "qwen4.attention.recurrent_layers",
        [kind == "linear_attention" for kind in text["layer_types"]],
    )
    # ple_layer_ids in HF config is 1-based (e.g. [2] -> layer index 1).
    writer.add_array(
        "qwen4.ple.layer_ids", [int(lid) - 1 for lid in text["ple_layer_ids"]]
    )
    add_qwen4_tokenizer(writer, source, int(text["vocab_size"]))


def add_vision_metadata(writer: gguf.GGUFWriter, config: dict, source: Path) -> None:
    text = config["text_config"]
    visual = config["vision_config"]
    writer.add_name(source.name + " vision")
    writer.add_string("clip.projector_type", "qwen3vl_merger")
    for key, value in {
        "image_size": math.isqrt(visual["num_position_embeddings"]) * visual["patch_size"],
        "patch_size": visual["patch_size"],
        "embedding_length": visual["hidden_size"],
        "feed_forward_length": visual["intermediate_size"],
        "block_count": visual["depth"],
        "attention.head_count": visual["num_heads"],
        "projection_dim": visual["out_hidden_size"],
        "spatial_merge_size": visual["spatial_merge_size"],
    }.items():
        writer.add_uint32("clip.vision." + key, int(value))
    writer.add_float32("clip.vision.attention.layer_norm_epsilon", float(text["rms_norm_eps"]))


def map_vision_name(name: str, vision_map: gguf.TensorNameMap) -> str:
    short = name.replace("model.visual.", "visual.", 1)
    if short.startswith("visual.merger."):
        suffix = short.removeprefix("visual.merger.")
        for old, new in (("norm.", "v.post_ln."), ("linear_fc1.", "mm.0."), ("linear_fc2.", "mm.2.")):
            if suffix.startswith(old):
                return new + suffix.removeprefix(old)
    mapped = vision_map.get_name(short, try_suffixes=(".weight", ".bias"))
    if mapped is None:
        raise ValueError(f"Unmapped vision tensor: {name}")
    return mapped


def write_vision_gguf(
    reader: SafetensorsReader, config: dict, source: Path, out_path: Path, weight_map: Dict[str, str]
) -> None:
    vision = gguf.GGUFWriter(out_path, "clip", use_temp_file=True)
    add_vision_metadata(vision, config, source)
    vision_map = gguf.get_tensor_name_map(
        gguf.MODEL_ARCH.MMPROJ, int(config["vision_config"]["depth"])
    )
    visual_names = sorted(k for k in weight_map if k.startswith("model.visual."))
    for name in visual_names:
        arr = reader.get_f32(name)
        if name == "model.visual.patch_embed.proj.weight":
            if arr.shape[2] != 2:
                raise ValueError(f"Expected 2 temporal patches, got {arr.shape}")
            vision.add_tensor("v.patch_embd.weight", np.ascontiguousarray(arr[:, :, 0]))
            vision.add_tensor("v.patch_embd.weight.1", np.ascontiguousarray(arr[:, :, 1]))
            continue
        mapped = map_vision_name(name, vision_map)
        vision.add_tensor(mapped, np.ascontiguousarray(arr))
    vision.write_header_to_file()
    vision.write_kv_data_to_file()
    vision.write_tensors_to_file(progress=True)
    vision.close()


def write_language_gguf(
    reader: SafetensorsReader,
    config: dict,
    source: Path,
    out_path: Path,
    weight_map: Dict[str, str],
) -> None:
    text = config["text_config"]
    num_layers = int(text["num_hidden_layers"])
    num_experts = int(text["num_experts"])
    hidden_size = int(text["hidden_size"])
    moe_inter = int(text["moe_intermediate_size"])
    key_heads = int(text["linear_num_key_heads"])
    key_dim = int(text["linear_key_head_dim"])
    val_dim = int(text["linear_value_head_dim"])
    ple_layer_ids = [int(lid) - 1 for lid in text["ple_layer_ids"]]
    split_ngram_parts = int(text["split_ngram_parts"])

    # Compute total PLE n-gram table rows across all shards.
    ple_layer = ple_layer_ids[0]
    ple_prefix = f"model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding"
    ple_total_rows = 0
    ple_head_dim = 0
    for s in range(split_ngram_parts):
        meta = reader.get_meta(f"{ple_prefix}.shard_{s}.weight")
        ple_total_rows += int(meta["shape"][0])
        ple_head_dim = int(meta["shape"][1])

    writer = gguf.GGUFWriter(out_path, "qwen4", use_temp_file=True)
    add_language_metadata(writer, config, source, ple_total_rows)

    def add_bf16(gguf_name: str, hf_name: str, data: np.ndarray | None = None) -> None:
        arr = reader.get_bf16_u16(hf_name) if data is None else np.ascontiguousarray(data)
        add_raw_tensor(writer, gguf_name, arr.view(np.uint8), arr.shape, GGUF_TYPE_BF16)

    def add_f32(gguf_name: str, data: np.ndarray) -> None:
        writer.add_tensor(gguf_name, np.ascontiguousarray(data, dtype=np.float32))

    def add_gemma_norm(gguf_name: str, hf_name: str) -> None:
        add_f32(gguf_name, reader.get_f32(hf_name) + 1.0)

    # 1. Token embedding, final hyper-connection mixer, lm_head
    add_bf16("token_embd.weight", "model.language_model.embed_tokens.weight")
    add_bf16("output.weight", "lm_head.weight")
    add_gemma_norm(
        "output_hc.norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight"
    )
    add_bf16(
        "output_hc.down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    )
    add_bf16(
        "output_hc.up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    )

    # 2. Per-layer weights
    for layer in range(num_layers):
        hf_l = f"model.language_model.layers.{layer}"
        gg_l = f"blk.{layer}"
        is_linear = text["layer_types"][layer] == "linear_attention"

        # HyperConnection (attention + mlp)
        for hc_hf, hc_gg in (
            ("attn_hyper_connection", "attn_hc"),
            ("mlp_hyper_connection", "mlp_hc"),
        ):
            add_gemma_norm(f"{gg_l}.{hc_gg}.norm.weight", f"{hf_l}.{hc_hf}.hc_norm.weight")
            add_bf16(f"{gg_l}.{hc_gg}.down.weight", f"{hf_l}.{hc_hf}.input_mix_weight_down.weight")
            add_bf16(f"{gg_l}.{hc_gg}.up.weight", f"{hf_l}.{hc_hf}.input_mix_weight_up.weight")
            add_bf16(
                f"{gg_l}.{hc_gg}.inject.weight", f"{hf_l}.{hc_hf}.block_inject_weight.weight"
            )

        # PLE (Per-Layer Embedding) on designated layer(s)
        if layer in ple_layer_ids:
            add_bf16(f"{gg_l}.ple.key.weight", f"{hf_l}.ple.key_proj.weight")
            add_bf16(f"{gg_l}.ple.value.weight", f"{hf_l}.ple.value_proj.weight")
            add_gemma_norm(f"{gg_l}.ple.norm_key.weight", f"{hf_l}.ple.norm_key.weight")
            add_gemma_norm(f"{gg_l}.ple.norm_query.weight", f"{hf_l}.ple.norm_query.weight")
            add_gemma_norm(f"{gg_l}.ple.norm_conv.weight", f"{hf_l}.ple.norm_conv.weight")
            add_f32(
                f"{gg_l}.ple.conv1d.weight", reader.get_f32(f"{hf_l}.ple.conv1d.weight").squeeze()
            )
            for buf_hf, buf_gg in (
                ("layer_multipliers", "multipliers"),
                ("ngram_heads_offsets", "offsets"),
                ("ngram_heads_vocab_sizes", "vocab_sizes"),
            ):
                arr, _, _ = reader.get_raw_view(f"{hf_l}.ple.ple_embedding.{buf_hf}")
                add_raw_tensor(
                    writer,
                    f"{gg_l}.ple.{buf_gg}",
                    np.ascontiguousarray(arr, dtype=np.int64),
                    arr.shape,
                    GGUF_TYPE_I64,
                )
            add_f32(
                f"{gg_l}.ple.ngram_embd.scale",
                reader.get_f32(f"{hf_l}.ple.ple_embedding.ngram_embedding.weight_scale"),
            )

            print(
                f"[convert] Merging {split_ngram_parts} FP8 PLE shards "
                f"({ple_total_rows} x {ple_head_dim} = "
                f"{ple_total_rows * ple_head_dim / (1024**3):.2f} GiB)...",
                flush=True,
            )
            ple_table = np.empty((ple_total_rows, ple_head_dim), dtype=np.uint8)
            row_cursor = 0
            for s in range(split_ngram_parts):
                shard_arr, dtype, _ = reader.get_raw_view(f"{ple_prefix}.shard_{s}.weight")
                if dtype != "F8_E4M3":
                    raise ValueError(f"Expected F8_E4M3 for PLE shard {s}, got {dtype}")
                n_rows = shard_arr.shape[0]
                ple_table[row_cursor : row_cursor + n_rows] = shard_arr
                row_cursor += n_rows
            add_raw_tensor(
                writer,
                f"{gg_l}.ple.ngram_embd.weight",
                ple_table,
                (ple_total_rows, ple_head_dim),
                GGUF_TYPE_FP8_E4M3,
            )

        # Attention / Linear Attention (GDN)
        if is_linear:
            first_v = 2 * key_heads * key_dim
            qkv = reader.get_bf16_u16(f"{hf_l}.linear_attn.in_proj_qkv.weight")
            qkv = np.concatenate(
                (qkv[:first_v], reorder_heads(qkv[first_v:], 0, key_heads, val_dim)), axis=0
            )
            add_bf16(f"{gg_l}.attn_qkv.weight", "", qkv)

            z = reorder_heads(
                reader.get_bf16_u16(f"{hf_l}.linear_attn.in_proj_z.weight"), 0, key_heads, val_dim
            )
            add_bf16(f"{gg_l}.attn_gate.weight", "", z)

            alpha = reorder_heads(
                reader.get_bf16_u16(f"{hf_l}.linear_attn.in_proj_a.weight"), 0, key_heads, 1
            )
            add_bf16(f"{gg_l}.ssm_alpha.weight", "", alpha)

            beta = reorder_heads(
                reader.get_bf16_u16(f"{hf_l}.linear_attn.in_proj_b.weight"), 0, key_heads, 1
            )
            add_bf16(f"{gg_l}.ssm_beta.weight", "", beta)

            conv = reader.get_f32(f"{hf_l}.linear_attn.conv1d.weight").squeeze()
            conv = np.concatenate(
                (conv[:first_v], reorder_heads(conv[first_v:], 0, key_heads, val_dim)), axis=0
            )
            add_f32(f"{gg_l}.ssm_conv1d.weight", conv)

            a_log = reorder_heads(
                reader.get_f32(f"{hf_l}.linear_attn.A_log"), 0, key_heads, 1
            )
            add_f32(f"{gg_l}.ssm_a_log", a_log)

            dt_bias = reorder_heads(
                reader.get_f32(f"{hf_l}.linear_attn.dt_bias"), 0, key_heads, 1
            )
            add_f32(f"{gg_l}.ssm_dt.bias", dt_bias)

            # Note: linear_attn.norm is standard RMSNorm (NOT Gemma +1.0).
            add_f32(f"{gg_l}.ssm_norm.weight", reader.get_f32(f"{hf_l}.linear_attn.norm.weight"))

            out_proj = reorder_heads(
                reader.get_bf16_u16(f"{hf_l}.linear_attn.out_proj.weight"), 1, key_heads, val_dim
            )
            add_bf16(f"{gg_l}.ssm_out.weight", "", out_proj)
        else:
            add_bf16(f"{gg_l}.attn_q.weight", f"{hf_l}.self_attn.q_proj.weight")
            add_bf16(f"{gg_l}.attn_k.weight", f"{hf_l}.self_attn.k_proj.weight")
            add_bf16(f"{gg_l}.attn_v.weight", f"{hf_l}.self_attn.v_proj.weight")
            add_bf16(f"{gg_l}.attn_output.weight", f"{hf_l}.self_attn.o_proj.weight")
            add_gemma_norm(f"{gg_l}.attn_q_norm.weight", f"{hf_l}.self_attn.q_norm.weight")
            add_gemma_norm(f"{gg_l}.attn_k_norm.weight", f"{hf_l}.self_attn.k_norm.weight")
            # QSA sparse attention indexer
            add_bf16(
                f"{gg_l}.qsa_qk.weight", f"{hf_l}.self_attn.indexer.index_qk_proj.weight"
            )
            add_gemma_norm(
                f"{gg_l}.qsa_q_norm.weight", f"{hf_l}.self_attn.indexer.q_layernorm.weight"
            )
            add_gemma_norm(
                f"{gg_l}.qsa_k_norm.weight", f"{hf_l}.self_attn.indexer.k_layernorm.weight"
            )

        # MoE Router + Shared Expert (BF16)
        add_bf16(f"{gg_l}.ffn_gate_inp.weight", f"{hf_l}.mlp.gate.weight")
        add_bf16(f"{gg_l}.ffn_gate_shexp.weight", f"{hf_l}.mlp.shared_expert.gate_proj.weight")
        add_bf16(f"{gg_l}.ffn_up_shexp.weight", f"{hf_l}.mlp.shared_expert.up_proj.weight")
        add_bf16(f"{gg_l}.ffn_down_shexp.weight", f"{hf_l}.mlp.shared_expert.down_proj.weight")
        add_bf16(f"{gg_l}.ffn_gate_inp_shexp.weight", f"{hf_l}.mlp.shared_expert_gate.weight")

        # MoE Routed Experts (256 x NVFP4) packed into 3D tensors [num_experts, out, in]
        for proj_hf, proj_gg, rows_e, cols_e in (
            ("gate_proj", "ffn_gate_exps", moe_inter, hidden_size),
            ("up_proj", "ffn_up_exps", moe_inter, hidden_size),
            ("down_proj", "ffn_down_exps", hidden_size, moe_inter),
        ):
            row_bytes = (cols_e // 64) * 36
            packed = np.empty((num_experts, rows_e, row_bytes), dtype=np.uint8)
            scales2 = np.empty((num_experts,), dtype=np.float32)
            for e in range(num_experts):
                base = f"{hf_l}.mlp.experts.{e}.{proj_hf}"
                w_u8, w_dt, _ = reader.get_raw_view(f"{base}.weight")
                s_u8, s_dt, _ = reader.get_raw_view(f"{base}.weight_scale")
                if w_dt != "U8" or s_dt != "F8_E4M3":
                    raise ValueError(f"Expected U8/F8_E4M3 for {base}, got {w_dt}/{s_dt}")
                packed[e] = repack_modelopt_nvfp4_to_gguf(w_u8, s_u8)
                s2 = reader.get_f32(f"{base}.weight_scale_2")
                scales2[e] = float(s2.reshape(-1)[0])
            add_raw_tensor(
                writer,
                f"{gg_l}.{proj_gg}.weight",
                packed,
                (num_experts, rows_e, cols_e),
                GGUF_TYPE_NVFP4,
            )
            add_f32(f"{gg_l}.{proj_gg}.scale", scales2)

        if (layer + 1) % 8 == 0 or layer == num_layers - 1:
            print(f"[convert] Prepared layer {layer + 1}/{num_layers}", flush=True)

    print(f"[convert] Writing language GGUF to {out_path} ...", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()


def convert(source: Path, output: Path, overwrite: bool) -> None:
    t0 = time.monotonic()
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen4_moe":
        raise ValueError(f"Expected model_type='qwen4_moe', got {config.get('model_type')}")

    output.mkdir(parents=True, exist_ok=True)
    lang_path = output / "Qwen4-35B-A3B-NVFP4.gguf"
    vision_path = output / "mmproj-Qwen4-35B-A3B-F32.gguf"
    if not overwrite and (lang_path.exists() or vision_path.exists()):
        raise FileExistsError(
            f"Output GGUF already exists in {output}; pass --overwrite to replace"
        )

    weight_map = json.loads(
        (source / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    reader = SafetensorsReader(source, weight_map)
    try:
        print(f"[convert] Exporting vision encoder -> {vision_path}", flush=True)
        write_vision_gguf(reader, config, source, vision_path, weight_map)
        print(f"[convert] Exporting language model -> {lang_path}", flush=True)
        write_language_gguf(reader, config, source, lang_path, weight_map)
    finally:
        reader.close()

    elapsed = time.monotonic() - t0
    print(f"[convert] Done in {elapsed:.1f}s: {lang_path} & {vision_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.source, args.output, args.overwrite)
