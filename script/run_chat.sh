#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

model_key="qwen3-vl-8b"
host="127.0.0.1"
port="8080"
context_tier="low"
mode="server"

while (($# > 0)); do
  case "$1" in
    --model)
      model_key="$2"
      shift 2
      ;;
    --host)
      host="$2"
      shift 2
      ;;
    --port)
      port="$2"
      shift 2
      ;;
    --context-tier)
      context_tier="$2"
      shift 2
      ;;
    --cli)
      mode="cli"
      shift
      ;;
    -h | --help)
      echo "Usage: ./script/run_chat.sh [--model qwen3-vl-8b|qwen3.8-27b-nvfp4|qwen3.8-27b-fp8|qwen4-35b-A3B-nvfp4|qwen4-35b-A3B-fp8|alpamayo2-edge|pi05-libero] [--context-tier low|medium|high] [--host 127.0.0.1] [--port 8080] [--cli]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "${mode}" == "cli" ]]; then
  exec python3 "${PROJECT_ROOT}/app/omni_chat.py" --url "http://${host}:${port}"
fi

case "${model_key}" in
  qwen3-vl-8b)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/qwen3_vl_8B_f16.conf"
    ;;
  qwen3.8-27b-nvfp4)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf"
    ;;
  qwen3.8-27b-fp8)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/qwen3_8_27B_fp8.conf"
    ;;
  qwen4-35b-A3B-nvfp4)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf"
    ;;
  qwen4-35b-A3B-fp8)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/qwen4-35b-A3B-fp8.conf"
    ;;
  alpamayo2-edge)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/alpamayo2_edge.conf"
    ;;
  pi05-libero)
    conf_path="${PROJECT_ROOT}/Omni-Runtime/inference/conf/pi05-libero.conf"
    ;;
  *)
    echo "Unsupported model: ${model_key}" >&2
    exit 1
    ;;
esac

cd "${PROJECT_ROOT}"
./script/build.sh --target //app:omni_chat_daemon

exec python3 "${PROJECT_ROOT}/app/omni_server.py" \
  --daemon "${PROJECT_ROOT}/bazel-bin/app/omni_chat_daemon" \
  --config "${conf_path}" \
  --model-name "${model_key}" \
  --context-tier "${context_tier}" \
  --host "${host}" \
  --port "${port}" \
  --cwd "${PROJECT_ROOT}"
