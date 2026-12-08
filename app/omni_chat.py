#!/usr/bin/env python3
"""Interactive Terminal Chat CLI for Omni-Runtime (connects to omni_server.py)."""

import argparse
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


DIM = "\033[90m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"


def encode_image_data_url(path_str: str) -> str:
    path = Path(path_str).expanduser().resolve()
    raw = path.read_bytes()
    ext = path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/webp" if ext == ".webp" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Omni-Runtime Interactive Terminal Chat")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Omni server base URL")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max generated tokens per turn")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"Cannot connect to Omni server at {base_url}: {exc}", file=sys.stderr)
        sys.exit(1)

    model_name = health.get("model", "omni-model")
    print(f"{GREEN}Connected to Omni-Runtime:{RESET} {model_name} ({health.get('backend', 'cuda')})")
    print(f"{DIM}Commands: /image <path> | /new | /cache on|off | /spec on|off | /quit{RESET}\n")

    history: List[Dict[str, Any]] = []
    pending_image: Optional[str] = None
    enable_cache = True
    enable_spec = True

    while True:
        try:
            user_input = input(f"{CYAN}You>{RESET} ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            print()
            continue

        if not user_input:
            continue
        if user_input in ("/quit", "/exit"):
            break
        if user_input == "/new":
            history.clear()
            pending_image = None
            print(f"{YELLOW}Started new conversation.{RESET}\n")
            continue
        if user_input.startswith("/image "):
            img_path = user_input[len("/image ") :].strip()
            if not Path(img_path).expanduser().is_file():
                print(f"{YELLOW}Image not found: {img_path}{RESET}\n")
                continue
            pending_image = encode_image_data_url(img_path)
            print(f"{GREEN}Attached image: {img_path}{RESET}\n")
            continue
        if user_input.startswith("/cache "):
            enable_cache = user_input.split()[1].lower() == "on"
            print(f"{YELLOW}Prefix cache = {enable_cache}{RESET}\n")
            continue
        if user_input.startswith("/spec "):
            enable_spec = user_input.split()[1].lower() == "on"
            print(f"{YELLOW}Speculative decoding = {enable_spec}{RESET}\n")
            continue

        if pending_image is not None:
            history.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": pending_image}},
                        {"type": "text", "text": user_input},
                    ],
                }
            )
            pending_image = None
        else:
            history.append({"role": "user", "content": user_input})

        req_id = f"cli-{os.getpid()}-{len(history)}"
        payload = json.dumps(
            {
                "request_id": req_id,
                "model": model_name,
                "messages": history,
                "stream": True,
                "max_tokens": args.max_tokens,
                "enable_prefix_cache": enable_cache,
                "enable_speculative": enable_spec,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        reasoning_acc: List[str] = []
        content_acc: List[str] = []
        stats: Dict[str, Any] = {}
        in_reasoning = False
        print(f"{GREEN}Assistant>{RESET} ", end="", flush=True)
        try:
            with urllib.request.urlopen(req, timeout=600.0) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    if "reasoning_content" in delta:
                        if not in_reasoning:
                            print(f"{DIM}<think>", end="", flush=True)
                            in_reasoning = True
                        text = delta["reasoning_content"]
                        reasoning_acc.append(text)
                        print(text, end="", flush=True)
                    if "content" in delta:
                        if in_reasoning:
                            print(f"</think>{RESET}\n", end="", flush=True)
                            in_reasoning = False
                        text = delta["content"]
                        content_acc.append(text)
                        print(text, end="", flush=True)
                    if "omni_stats" in chunk:
                        stats = chunk["omni_stats"]
        except KeyboardInterrupt:
            cancel_req = urllib.request.Request(
                f"{base_url}/v1/cancel",
                data=json.dumps({"request_id": req_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(cancel_req, timeout=2.0).read()
            except Exception:
                pass
            print(f"{RESET}\n{YELLOW}[Cancelled]{RESET}")
        if in_reasoning:
            print(RESET, end="")
        print()
        if stats:
            ttft_ms = stats.get("vision_time_ms", 0.0) + stats.get("prefill_time_ms", 0.0)
            trunc_note = (
                f" | {YELLOW}Truncated: max_tokens reached{DIM}"
                if stats.get("is_truncated", False)
                else ""
            )
            print(
                f"{DIM}[TTFT={ttft_ms:.1f}ms | PrefixHit={stats.get('cached_prefix_tokens', 0)} tok "
                f"| DeltaPrefill={stats.get('prefill_tokens', 0)} tok ({stats.get('prefill_tps', 0.0):.2f} tok/s) "
                f"| ViTCache={stats.get('is_vision_cache_hit', False)} "
                f"| Decode={stats.get('decode_tps', 0.0):.2f} tok/s "
                f"| Step={stats.get('avg_tok_per_step', 1.0):.2f} tok/step{trunc_note}]{RESET}\n"
            )
        full_reply = (
            f"<think>{''.join(reasoning_acc)}</think>\n\n{''.join(content_acc)}"
            if reasoning_acc
            else "".join(content_acc)
        )
        history.append({"role": "assistant", "content": full_reply})


if __name__ == "__main__":
    main()
