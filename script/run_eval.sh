#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly VENV_DIR="${OMNI_EVAL_VENV:-${HOME}/.cache/omni-runtime/eval-venv}"
readonly PIP_INDEX_URL="${OMNI_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

function usage() {
  cat <<'USAGE'
Usage:
  ./script/run_eval.sh eval [eval_omni.py eval options...]
  ./script/run_eval.sh ppl  [eval_omni.py ppl options...]
  ./script/run_eval.sh compare <dir_or_summary.json...>
  ./script/run_eval.sh setup

Examples:
  # 1. Smoke test (GSM8K + MMStar, 5 samples each) on qwen4-35b-A3B-fp8
  ./script/run_eval.sh eval --models qwen4-35b-A3B-fp8 --suite smoke --limit 5

  # 2. Full single-image VLM comparison across FP8 and NVFP4
  ./script/run_eval.sh eval --models qwen4-35b-A3B-fp8 qwen4-35b-A3B-nvfp4 --suite vlm --limit 100

  # 3. Speculative decoding A/B lossless check
  ./script/run_eval.sh eval --models qwen4-35b-A3B-fp8 --datasets gsm8k --limit 50 --speculative-ab

  # 4. C++ WikiText-2 Perplexity & KLD quantization fidelity comparison (NVFP4 vs FP8)
  ./script/run_eval.sh ppl --models qwen4-35b-A3B-fp8 qwen4-35b-A3B-nvfp4 --ref-model qwen4-35b-A3B-fp8 --max-windows 16
USAGE
}

function ensure_bazel_version() {
  if [[ -z "${USE_BAZEL_VERSION:-}" && -d "${HOME}/.cache/bazelisk/downloads/metadata/bazelbuild" ]]; then
    local cached
    cached="$(ls "${HOME}/.cache/bazelisk/downloads/metadata/bazelbuild" 2>/dev/null | sed -n 's/^bazel-\([0-9.]*\)-.*/\1/p' | head -n 1 || true)"
    if [[ -n "${cached}" ]]; then
      export USE_BAZEL_VERSION="${cached}"
    fi
  fi
}

function ensure_venv() {
  if [[ -x "${VENV_DIR}/bin/python" ]] && "${VENV_DIR}/bin/python" -c "import evalscope, langdetect, nltk" >/dev/null 2>&1; then
    return 0
  fi
  echo "[run_eval] Setting up EvalScope virtualenv at ${VENV_DIR} ..."
  mkdir -p "$(dirname "${VENV_DIR}")"
  if command -v uv >/dev/null 2>&1; then
    [[ -x "${VENV_DIR}/bin/python" ]] || uv venv --python 3.12 "${VENV_DIR}"
    uv pip install --python "${VENV_DIR}/bin/python" -i "${PIP_INDEX_URL}" "evalscope[vlmeval,ifeval]" openai pillow
  else
    [[ -x "${VENV_DIR}/bin/python" ]] || python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install -i "${PIP_INDEX_URL}" "evalscope[vlmeval,ifeval]" openai pillow
  fi
  "${VENV_DIR}/bin/python" -c "from evalscope.utils.resource_utils import check_nltk_data; check_nltk_data('punkt_tab')" || true
}

if (($# == 0)) || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  usage
  exit 0
fi

subcmd="$1"
shift

case "${subcmd}" in
  setup)
    ensure_venv
    echo "[run_eval] EvalScope environment ready: ${VENV_DIR}"
    "${VENV_DIR}/bin/evalscope" --version
    ;;
  eval)
    ensure_venv
    ensure_bazel_version
    cd "${PROJECT_ROOT}"
    if [[ ! -x "${PROJECT_ROOT}/bazel-bin/app/omni_chat_daemon" ]]; then
      ./script/build.sh --target //app:omni_chat_daemon
    fi
    exec "${VENV_DIR}/bin/python" "${PROJECT_ROOT}/tools/eval_omni.py" eval "$@"
    ;;
  ppl)
    ensure_venv
    ensure_bazel_version
    cd "${PROJECT_ROOT}"
    if [[ ! -x "${PROJECT_ROOT}/bazel-bin/app/omni_ppl_eval" ]]; then
      ./script/build.sh --target //app:omni_ppl_eval
    fi
    exec "${VENV_DIR}/bin/python" "${PROJECT_ROOT}/tools/eval_omni.py" ppl "$@"
    ;;
  compare)
    ensure_venv
    exec "${VENV_DIR}/bin/python" "${PROJECT_ROOT}/tools/eval_omni.py" compare "$@"
    ;;
  *)
    echo "Unknown subcommand: ${subcmd}" >&2
    usage
    exit 1
    ;;
esac
