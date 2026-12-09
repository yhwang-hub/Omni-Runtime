#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B-Dflash2-FP8 checkpoint to Omni-Runtime GGUF.

Preserves lossless per-channel FP8 E4M3FN weights (GGUF type 43) together with their
per-channel F32 weight_scale vectors for fc, attention Q/K/V/O, and MLP gate/up/down,
while keeping norms in F32 and conv/selector projections in BF16.
"""

from __future__ import annotations

import argparse
import json
import mmap
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import gguf
import numpy as np

DEFAULT_MODEL_PATH = Path(
    "/home/wangyh/workspace/MultimodalModels/Qwen4-35B-A3B-Dflash2-FP8"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "model" / "Qwen4-35B-A3B-Dflash2-FP8"

GGUF_TYPE_BF16 = gguf.GGMLQuantizationType.BF16
GGUF_TYPE_FP8_E4M3 = 43  # Omni-Runtime GGUF E4M3FN extension


def load_safetensors(path: Path) -> Tuple[mmap.mmap, object, Dict[str, dict], int]:
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    header_len = struct.unpack("<Q", mm[:8])[0]
    header = json.loads(mm[8 : 8 + header_len])
    return mm, f, header, 8 + header_len


def read_bf16_u16(mm: mmap.mmap, data_offset: int, meta: dict) -> np.ndarray:
    start, end = meta["data_offsets"]
    shape = tuple(meta["shape"])
    dtype = meta["dtype"]
    buf = memoryview(mm)[data_offset + start : data_offset + end]
    if dtype == "BF16":
        return np.ascontiguousarray(np.frombuffer(buf, dtype=np.uint16).reshape(shape))
    if dtype == "F32":
        u32 = np.ascontiguousarray(np.frombuffer(buf, dtype=np.float32).reshape(shape)).view(
            np.uint32
        )
        rounding = 0x7FFF + ((u32 >> 16) & 1)
        return ((u32 + rounding) >> 16).astype(np.uint16)
    raise ValueError(f"Unsupported dtype {dtype} for BF16 read")


def read_fp8_u8(mm: mmap.mmap, data_offset: int, meta: dict) -> np.ndarray:
    start, end = meta["data_offsets"]
    shape = tuple(meta["shape"])
    dtype = meta["dtype"]
    if dtype != "F8_E4M3":
        raise ValueError(f"Expected F8_E4M3 tensor, got {dtype}")
    buf = memoryview(mm)[data_offset + start : data_offset + end]
    return np.ascontiguousarray(np.frombuffer(buf, dtype=np.uint8).reshape(shape))


def read_f32(mm: mmap.mmap, data_offset: int, meta: dict) -> np.ndarray:
    start, end = meta["data_offsets"]
    shape = tuple(meta["shape"])
    dtype = meta["dtype"]
    buf = memoryview(mm)[data_offset + start : data_offset + end]
    if dtype == "F32":
        return np.array(np.frombuffer(buf, dtype=np.float32).reshape(shape), copy=True)
    if dtype == "BF16":
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        return np.ascontiguousarray((u16.astype(np.uint32) << 16).view(np.float32))
    raise ValueError(f"Unsupported dtype {dtype} for F32 read")


def add_bf16(writer: gguf.GGUFWriter, name: str, arr_u16: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(arr_u16)
    writer.add_tensor(
        name,
        contiguous.view(np.int8),
        raw_shape=contiguous.shape,
        raw_dtype=GGUF_TYPE_BF16,
    )


def add_fp8(writer: gguf.GGUFWriter, name: str, arr_u8: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(arr_u8)
    writer.add_tensor(
        name,
        contiguous.view(np.int8),
        raw_shape=contiguous.shape,
        raw_dtype=GGUF_TYPE_FP8_E4M3,
    )


def add_f32(writer: gguf.GGUFWriter, name: str, arr_f32: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr_f32, dtype=np.float32))


def add_fp8_linear(
    writer: gguf.GGUFWriter,
    mm: mmap.mmap,
    data_offset: int,
    header: Dict[str, dict],
    hf_prefix: str,
    gg_prefix: str,
) -> None:
    w_meta = header[f"{hf_prefix}.weight"]
    s_meta = header[f"{hf_prefix}.weight_scale"]
    w = read_fp8_u8(mm, data_offset, w_meta)
    s = read_f32(mm, data_offset, s_meta).reshape(-1)
    if s.shape[0] != w.shape[0]:
        raise ValueError(
            f"Per-channel scale length mismatch for {hf_prefix}: {s.shape} vs weight {w.shape}"
        )
    if not np.isfinite(s).all() or not (s > 0).all():
        raise ValueError(f"Invalid FP8 scale values for {hf_prefix}.weight_scale")
    add_fp8(writer, f"{gg_prefix}.weight", w)
    add_f32(writer, f"{gg_prefix}.weight_scale", s)


def add_metadata(writer: gguf.GGUFWriter, config: dict, source: Path) -> None:
    dflash = config["dflash_config"]
    writer.add_name(source.name)
    writer.add_string("dflash2.quantization", "fp8_channel")
    writer.add_uint32("dflash2.block_count", int(config["num_hidden_layers"]))
    writer.add_uint32("dflash2.embedding_length", int(config["hidden_size"]))
    writer.add_uint32("dflash2.feed_forward_length", int(config["intermediate_size"]))
    writer.add_uint32("dflash2.attention.head_count", int(config["num_attention_heads"]))
    writer.add_uint32("dflash2.attention.head_count_kv", int(config["num_key_value_heads"]))
    writer.add_uint32("dflash2.attention.key_length", int(config["head_dim"]))
    writer.add_uint32("dflash2.sliding_window", int(config["sliding_window"]))
    writer.add_uint32("dflash2.vocab_size", int(config["vocab_size"]))
    writer.add_uint32("dflash2.block_size", int(dflash["block_size"]))
    writer.add_uint32("dflash2.mask_token_id", int(dflash["mask_token_id"]))
    writer.add_uint32("dflash2.conv.kernel_size", int(dflash["conv_kernel_size"]))
    writer.add_uint32("dflash2.conv.group_size", int(dflash["conv_group_size"]))
    writer.add_uint32("dflash2.selector.rank", int(dflash["selector_rank"]))
    writer.add_uint32("dflash2.selector.top_k", int(dflash["selector_top_k"]))
    writer.add_float32("dflash2.rope.freq_base", float(config["rope_theta"]))
    writer.add_float32("dflash2.attention.layer_norm_rms_epsilon", float(config["rms_norm_eps"]))
    writer.add_array("dflash2.target_layer_ids", [int(x) for x in dflash["target_layer_ids"]])


def convert(source: Path, output_dir: Path, overwrite: bool) -> Path:
    t0 = time.monotonic()
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if "DFlash2DraftModel" not in (config.get("architectures") or []):
        raise ValueError(f"Expected DFlash2DraftModel, got {config.get('architectures')}")
    quant = config.get("quantization_config", {})
    if quant.get("quant_method") != "compressed-tensors" or quant.get("format") != "float-quantized":
        raise ValueError(f"Expected compressed-tensors float-quantized FP8 config, got {quant}")
    safetensors_path = source / "model.safetensors"
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Missing {safetensors_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "Qwen4-35B-A3B-Dflash2-FP8.gguf"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} already exists; pass --overwrite to replace")

    mm, f, header, data_offset = load_safetensors(safetensors_path)
    try:
        writer = gguf.GGUFWriter(out_path, "dflash2", use_temp_file=True)
        add_metadata(writer, config, source)

        # Global tensors
        add_fp8_linear(writer, mm, data_offset, header, "fc", "dflash2.fc")
        add_f32(
            writer,
            "dflash2.hidden_norm.weight",
            read_f32(mm, data_offset, header["hidden_norm.weight"]),
        )
        add_f32(
            writer,
            "dflash2.output_norm.weight",
            read_f32(mm, data_offset, header["norm.weight"]),
        )
        add_bf16(
            writer,
            "dflash2.selector.hidden_proj.weight",
            read_bf16_u16(mm, data_offset, header["candidate_selector.hidden_projection.weight"]),
        )
        add_bf16(
            writer,
            "dflash2.selector.pred_codebook",
            read_bf16_u16(mm, data_offset, header["candidate_selector.predecessor_codebook"]),
        )
        add_bf16(
            writer,
            "dflash2.selector.succ_codebook",
            read_bf16_u16(mm, data_offset, header["candidate_selector.successor_codebook"]),
        )

        # Per-layer tensors
        num_layers = int(config["num_hidden_layers"])
        for layer in range(num_layers):
            hf = f"layers.{layer}"
            gg = f"dflash2.blk.{layer}"
            add_f32(
                writer,
                f"{gg}.attn_norm.weight",
                read_f32(mm, data_offset, header[f"{hf}.input_layernorm.weight"]),
            )
            add_f32(
                writer,
                f"{gg}.ffn_norm.weight",
                read_f32(mm, data_offset, header[f"{hf}.post_attention_layernorm.weight"]),
            )
            add_f32(
                writer,
                f"{gg}.attn_conv.base",
                read_f32(mm, data_offset, header[f"{hf}.attention_conv.base_kernel"]),
            )
            add_bf16(
                writer,
                f"{gg}.attn_conv.proj.weight",
                read_bf16_u16(
                    mm, data_offset, header[f"{hf}.attention_conv.kernel_projection.weight"]
                ),
            )
            add_f32(
                writer,
                f"{gg}.mlp_conv.base",
                read_f32(mm, data_offset, header[f"{hf}.mlp_conv.base_kernel"]),
            )
            add_bf16(
                writer,
                f"{gg}.mlp_conv.proj.weight",
                read_bf16_u16(mm, data_offset, header[f"{hf}.mlp_conv.kernel_projection.weight"]),
            )
            for hf_sub, gg_sub in (
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.o_proj", "attn_output"),
                ("mlp.gate_proj", "ffn_gate"),
                ("mlp.up_proj", "ffn_up"),
                ("mlp.down_proj", "ffn_down"),
            ):
                add_fp8_linear(writer, mm, data_offset, header, f"{hf}.{hf_sub}", f"{gg}.{gg_sub}")
            add_f32(
                writer,
                f"{gg}.attn_q_norm.weight",
                read_f32(mm, data_offset, header[f"{hf}.self_attn.q_norm.weight"]),
            )
            add_f32(
                writer,
                f"{gg}.attn_k_norm.weight",
                read_f32(mm, data_offset, header[f"{hf}.self_attn.k_norm.weight"]),
            )

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
    finally:
        mm.close()
        f.close()

    print(
        f"[convert] Exported {out_path} ({out_path.stat().st_size / (1024**2):.1f} MiB) "
        f"in {time.monotonic() - t0:.2f}s",
        flush=True,
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.source, args.output, args.overwrite)
