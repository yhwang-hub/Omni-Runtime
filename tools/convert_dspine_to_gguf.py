#!/usr/bin/env python3
"""Convert a Tencent DSpine checkpoint (e.g. Qwen3.8-27B-DSpine-b16) to Omni-Runtime GGUF."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open

DEFAULT_MODEL_PATH = Path(
    "/home/wangyh/workspace/MultimodalModels/QwenModels/Qwen3.8-27B-DSpine-b16"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "model" / "qwen3.8-27B-DSpine-b16"


def quantize_q8_0(tensor: torch.Tensor) -> np.ndarray:
    """Quantize a 2D tensor [rows, cols] (cols % 32 == 0) into ggml Q8_0 blocks (34B / 32 elems)."""
    if tensor.ndim != 2 or tensor.shape[1] % 32 != 0:
        raise ValueError(f"Q8_0 requires 2D tensor with cols % 32 == 0, got {tuple(tensor.shape)}")
    data = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    rows, cols = data.shape
    blocks = data.reshape(rows, cols // 32, 32)
    absmax = blocks.abs().amax(dim=-1, keepdim=True)
    scales = (absmax / 127.0).to(torch.float16)
    scales_f32 = scales.to(torch.float32)
    inv_scales = torch.where(scales_f32 > 0.0, 1.0 / scales_f32, torch.zeros_like(scales_f32))
    quantized = torch.round(blocks * inv_scales).clamp(-127.0, 127.0).to(torch.int8)
    scale_bytes = scales.numpy().view(np.uint8).reshape(rows, cols // 32, 2)
    quant_bytes = quantized.numpy().view(np.uint8).reshape(rows, cols // 32, 32)
    packed = np.concatenate((scale_bytes, quant_bytes), axis=-1)
    return np.ascontiguousarray(packed.reshape(rows, (cols // 32) * 34))


def to_bf16_u16(tensor: torch.Tensor) -> np.ndarray:
    data = tensor.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return np.ascontiguousarray(data.view(torch.uint16).numpy())


def validate_config_and_versions(config: dict, tensors: dict[str, torch.Tensor]) -> None:
    dflash = config.get("dflash_config", {})
    bridge = dflash.get("selected_prefix_code_bridge", {})
    refine = dflash.get("selected_prefix_last_write_refine", {})
    if config.get("hidden_act") != "silu" or config.get("attention_bias", False):
        raise ValueError("DSpine converter requires SiLU and attention_bias=false")
    if not dflash.get("draft_block_causal", False):
        raise ValueError("DSpine converter requires draft_block_causal=true")
    if dflash.get("selected_prefix_feature_write_mode") != "independent":
        raise ValueError("DSpine converter requires independent feature writes")
    if dflash.get("selected_prefix_terminal", True):
        raise ValueError("DSpine converter requires selected_prefix_terminal=false")
    if refine.get("kind") != "exact_sender" or int(refine.get("version", 0)) != 1:
        raise ValueError("DSpine converter requires exact_sender refinement version 1")
    if int(bridge.get("code_size", 0)) <= 0 or int(bridge.get("rank", 0)) <= 0:
        raise ValueError("Missing selected_prefix_code_bridge dimensions")
    for key in (
        "draft_block_causal_version",
        "last_write_refine_version",
        "selected_prefix_bridge.independent_write_version",
        "selected_prefix_bridge.terminal_disabled_version",
    ):
        if key in tensors and int(tensors[key].item()) != 1:
            raise ValueError(f"Unsupported DSpine version tensor {key}={tensors[key].item()}")
    out_w = tensors.get("selected_prefix_bridge.out.weight")
    if out_w is not None and bool(torch.any(out_w != 0).item()):
        raise ValueError("Expected zero selected_prefix_bridge.out.weight")


def add_metadata(writer: gguf.GGUFWriter, config: dict, source: Path) -> None:
    dflash = config["dflash_config"]
    bridge = dflash["selected_prefix_code_bridge"]
    refine = dflash["selected_prefix_last_write_refine"]
    writer.add_name(source.name)
    writer.add_uint32("dspine.block_count", int(config["num_hidden_layers"]))
    writer.add_uint32("dspine.embedding_length", int(config["hidden_size"]))
    writer.add_uint32("dspine.feed_forward_length", int(config["intermediate_size"]))
    writer.add_uint32("dspine.attention.head_count", int(config["num_attention_heads"]))
    writer.add_uint32("dspine.attention.head_count_kv", int(config["num_key_value_heads"]))
    writer.add_uint32("dspine.attention.key_length", int(config["head_dim"]))
    writer.add_uint32("dspine.sliding_window", int(config["sliding_window"]))
    writer.add_uint32("dspine.vocab_size", int(config["vocab_size"]))
    writer.add_uint32("dspine.target_layer_count", int(config["num_target_layers"]))
    writer.add_uint32("dspine.block_size", int(config["block_size"]))
    writer.add_uint32("dspine.mask_token_id", int(dflash["mask_token_id"]))
    writer.add_uint32("dspine.bridge.code_size", int(bridge["code_size"]))
    writer.add_uint32("dspine.bridge.rank", int(bridge["rank"]))
    writer.add_uint32("dspine.refine.head_topk", int(refine["head_topk"]))
    writer.add_float32("dspine.rope.freq_base", float(config["rope_theta"]))
    writer.add_float32("dspine.attention.layer_norm_rms_epsilon", float(config["rms_norm_eps"]))
    writer.add_float32("dspine.bridge.epsilon", float(bridge["eps"]))
    writer.add_array("dspine.target_layer_ids", [int(x) for x in dflash["target_layer_ids"]])


def compute_tsv(
    codebook: torch.Tensor,
    pred_gate: torch.Tensor,
    prev_w: torch.Tensor,
    code_size: int,
    chunk: int = 16384,
) -> np.ndarray:
    """Precompute TSV [V, 2R] = (sqrt(C) * codebook) @ [predecessor_gate; prev]^T in BF16."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pv = torch.cat((pred_gate, prev_w), dim=0).to(dtype=torch.bfloat16, device=device)
    pv_t = pv.t().contiguous()
    vocab_size = codebook.shape[0]
    out_dim = pv.shape[0]
    sqrt_c = math.sqrt(float(code_size))
    result = np.empty((vocab_size, out_dim), dtype=np.uint16)
    for start in range(0, vocab_size, chunk):
        end = min(start + chunk, vocab_size)
        scaled = (codebook[start:end].to(dtype=torch.float32, device=device) * sqrt_c).to(
            torch.bfloat16
        )
        prod = torch.matmul(scaled, pv_t).to(dtype=torch.bfloat16, device="cpu").contiguous()
        result[start:end] = prod.view(torch.uint16).numpy()
    return result


def add_bf16_tensor(writer: gguf.GGUFWriter, name: str, arr_u16: np.ndarray) -> None:
    writer.add_tensor(
        name,
        arr_u16,
        raw_shape=tuple(arr_u16.shape),
        raw_dtype=gguf.GGMLQuantizationType.BF16,
    )


def add_q8_tensor(writer: gguf.GGUFWriter, name: str, tensor: torch.Tensor) -> None:
    packed = quantize_q8_0(tensor)
    writer.add_tensor(
        name,
        packed,
        raw_shape=tuple(packed.shape),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )


def add_f32_tensor(writer: gguf.GGUFWriter, name: str, tensor: torch.Tensor) -> None:
    arr = np.ascontiguousarray(tensor.detach().to(dtype=torch.float32, device="cpu").numpy())
    writer.add_tensor(name, arr)


def convert(model_dir: Path, output_dir: Path, overwrite: bool) -> Path:
    config = json.loads((model_dir / "config.json").read_text())
    safetensors_path = model_dir / "model.safetensors"
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Missing {safetensors_path}")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    validate_config_and_versions(config, tensors)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_dir.name}-Q8_0.gguf"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")

    writer = gguf.GGUFWriter(str(output_path), arch="dspine")
    add_metadata(writer, config, model_dir)

    num_layers = int(config["num_hidden_layers"])
    code_size = int(config["dflash_config"]["selected_prefix_code_bridge"]["code_size"])

    # Context feature projection (Q8_0) + norms (F32).
    add_q8_tensor(writer, "dspine.fc.weight", tensors["fc.weight"])
    add_f32_tensor(writer, "dspine.hidden_norm.weight", tensors["hidden_norm.weight"])
    add_f32_tensor(writer, "dspine.output_norm.weight", tensors["norm.weight"])

    # 5 Transformer layers: projections in Q8_0, norms in F32.
    for layer in range(num_layers):
        src = f"layers.{layer}."
        dst = f"dspine.blk.{layer}."
        add_f32_tensor(writer, dst + "attn_norm.weight", tensors[src + "input_layernorm.weight"])
        add_f32_tensor(
            writer, dst + "ffn_norm.weight", tensors[src + "post_attention_layernorm.weight"]
        )
        add_f32_tensor(writer, dst + "attn_q_norm.weight", tensors[src + "self_attn.q_norm.weight"])
        add_f32_tensor(writer, dst + "attn_k_norm.weight", tensors[src + "self_attn.k_norm.weight"])
        add_q8_tensor(writer, dst + "attn_q.weight", tensors[src + "self_attn.q_proj.weight"])
        add_q8_tensor(writer, dst + "attn_k.weight", tensors[src + "self_attn.k_proj.weight"])
        add_q8_tensor(writer, dst + "attn_v.weight", tensors[src + "self_attn.v_proj.weight"])
        add_q8_tensor(writer, dst + "attn_output.weight", tensors[src + "self_attn.o_proj.weight"])
        add_q8_tensor(writer, dst + "ffn_gate.weight", tensors[src + "mlp.gate_proj.weight"])
        add_q8_tensor(writer, dst + "ffn_up.weight", tensors[src + "mlp.up_proj.weight"])
        add_q8_tensor(writer, dst + "ffn_down.weight", tensors[src + "mlp.down_proj.weight"])

    # Code bridge weights kept in BF16 / F32 for exact refinement accuracy.
    packed_proj = torch.cat(
        (
            tensors["selected_prefix_bridge.gate.weight"],
            tensors["selected_prefix_bridge.predecessor_gate.weight"],
            tensors["selected_prefix_bridge.prev.weight"],
        ),
        dim=0,
    )
    add_bf16_tensor(writer, "dspine.bridge.proj.weight", to_bf16_u16(packed_proj))
    add_f32_tensor(writer, "dspine.bridge.gate_bias", tensors["selected_prefix_bridge.gate.bias"])

    early_reads = tensors["selected_prefix_bridge.early_read_weights"]
    writes = tensors["selected_prefix_bridge.feature_write_weights"]
    for layer in range(num_layers):
        read_w = (
            early_reads[layer]
            if layer < num_layers - 1
            else tensors["selected_prefix_bridge.read_weight"]
        )
        add_bf16_tensor(writer, f"dspine.bridge.blk.{layer}.read.weight", to_bf16_u16(read_w))
        add_bf16_tensor(
            writer, f"dspine.bridge.blk.{layer}.write.weight", to_bf16_u16(writes[layer])
        )

    tsv = compute_tsv(
        tensors["selected_prefix_bridge.codebook"],
        tensors["selected_prefix_bridge.predecessor_gate.weight"],
        tensors["selected_prefix_bridge.prev.weight"],
        code_size,
    )
    add_bf16_tensor(writer, "dspine.bridge.tsv", tsv)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    build_bazel = output_dir / "BUILD.bazel"
    build_bazel.write_text(
        'package(default_visibility = ["//visibility:public"])\n\n'
        "filegroup(\n"
        '    name = "models",\n'
        "    srcs = [\n"
        f'        "{output_path.name}",\n'
        "    ],\n"
        ")\n"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = convert(args.model, args.output_dir, args.overwrite)
    size_gib = out.stat().st_size / (1024**3)
    print(f"Exported DSpine GGUF: {out} ({size_gib:.2f} GiB)")


if __name__ == "__main__":
    main()
