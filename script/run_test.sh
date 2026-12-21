# Build script for Omni-Runtime.
# Usage examples are listed in the usage function below.
#!/usr/bin/env bash

set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

build_mode="opt"
job_count="$(nproc)"
target_list=()
test_filter=""
test_output="errors"
compute_backend=""
is_clean_enabled=false
is_keep_going_enabled=false
is_verbose_enabled=false

function info() {
  printf '\033[1;34m[INFO]\033[0m %s\n' "$*"
}

function error() {
  printf '\033[1;31m[ERROR]\033[0m %s\n' "$*"
}

function success() {
  printf '\033[1;32m[OK]\033[0m %s\n' "$*"
}

function usage() {
  # Keep this help text synchronized with the script options and examples.
  cat <<'USAGE'
Usage: script/run_test.sh [options]

Options:
  -m, --mode <mode>          Build mode: opt or dbg. Default: opt.
  -j, --jobs <count>         Parallel build jobs. Default: number of CPU cores.
                              Local test binaries run serially on the shared GPU.
  -t, --target <label>       Bazel test target to run. Can be repeated.
                              Default: //...
  -f, --test-filter <filter> GoogleTest filter, for example AddKernelTest.*.
  -o, --test-output <mode>   Bazel test output mode: summary, errors, all, streamed.
                              Default: errors.
                              A single Qwen inference target with all or
                              streamed uses bazel run for unbuffered tokens.
                              Streamed tests always rerun.
      --backend <name>       Select the backend for other tests: auto, cuda, opencl.
                              Qwen3-VL uses the YAML referenced by graph_path in its .conf.
  -c, --clean                Remove the Bazel output base before testing.
  -k, --keep-going           Continue after a test failure when possible.
  -v, --verbose              Print the executed Bazel commands.
  -h, --help                 Show this help message.

Examples:
  ./script/run_test.sh
  ./script/run_test.sh --test-output all
  ./script/run_test.sh --test-filter AddKernelTest.*
  ./script/run_test.sh --target //Omni-Runtime/kernels:kernels_tests
  ./script/run_test.sh --target //Omni-Runtime/memory:memory_test
USAGE
}

function require_bazel() {
  # Bazel is the only build system used by this repository.
  if ! command -v bazel >/dev/null 2>&1; then
    error "Bazel is not installed or not in PATH."
    exit 1
  fi
}

function ensure_cuda_environment() {
  # CUDA_HOME and CUDA_PATH are optional but are set when the default toolkit is present.
  if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]]; then
    export CUDA_HOME="/usr/local/cuda"
  fi

  if [[ -z "${CUDA_PATH:-}" && -n "${CUDA_HOME:-}" ]]; then
    export CUDA_PATH="${CUDA_HOME}"
  fi
}

function parse_arguments() {
  # Parse long and short options. Every option requires an explicit value.
  while (($# > 0)); do
    case "$1" in
      -m | --mode)
        if (($# < 2)); then
          error "Option $1 requires a value."
          exit 1
        fi
        build_mode="$2"
        shift 2
        ;;
      -j | --jobs)
        if (($# < 2)); then
          error "Option $1 requires a value."
          exit 1
        fi
        job_count="$2"
        shift 2
        ;;
      -t | --target)
        if (($# < 2)); then
          error "Option $1 requires a value."
          exit 1
        fi
        target_list+=("$2")
        shift 2
        ;;
      -f | --test-filter)
        if (($# < 2)); then
          error "Option $1 requires a value."
          exit 1
        fi
        test_filter="$2"
        shift 2
        ;;
      -o | --test-output)
        if (($# < 2)); then
          error "Option $1 requires a value."
          exit 1
        fi
        test_output="$2"
        shift 2
        ;;
      --backend)
        if (($# < 2)); then
          error "Option $1 requires a value."
          exit 1
        fi
        compute_backend="$2"
        shift 2
        ;;
      -c | --clean)
        is_clean_enabled=true
        shift
        ;;
      -k | --keep-going)
        is_keep_going_enabled=true
        shift
        ;;
      -v | --verbose)
        is_verbose_enabled=true
        shift
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *)
        error "Unknown option: $1"
        usage
        exit 1
        ;;
    esac
  done

  if [[ "${build_mode}" != "opt" && "${build_mode}" != "dbg" ]]; then
    error "Invalid build mode: ${build_mode}. Supported values are opt and dbg."
    exit 1
  fi

  if ! [[ "${job_count}" =~ ^[1-9][0-9]*$ ]]; then
    error "Invalid job count: ${job_count}. It must be a positive integer."
    exit 1
  fi

  case "${test_output}" in
    summary | errors | all | streamed) ;;
    *)
      error "Invalid test output mode: ${test_output}. Supported values are summary, errors, all, and streamed."
      exit 1
      ;;
  esac

  if ((${#target_list[@]} == 0)); then
    target_list=("//...")
  fi
}

function run_tests() {
  # Run all test targets by default. Use --target and --test-filter to narrow the run.
  cd "${PROJECT_ROOT}"

  if [[ "${is_clean_enabled}" == true ]]; then
    info "Cleaning Bazel output base..."
    bazel clean --expunge
  fi

  local is_model_streaming=false
  local bazel_command="test"
  if [[ ("${test_output}" == "all" || "${test_output}" == "streamed") &&
        ${#target_list[@]} -eq 1 &&
        ("${target_list[0]}" == "//example:qwen3_vl_inference_test" ||
         "${target_list[0]}" == "//example:qwen3.8_27B_nvfp4_inference_test" ||
         "${target_list[0]}" == "//example:qwen3.8_27B_fp8_inference_test" ||
         "${target_list[0]}" == "//example:alpamayo2_edge_test") ]]; then
    is_model_streaming=true
    bazel_command="run"
    info "Running the model inference test binary with live token output (bazel run)."
  fi

  local bazel_arguments=(
    "${bazel_command}"
    "--compilation_mode=${build_mode}"
    "--jobs=${job_count}"
  )

  if [[ "${is_model_streaming}" == true ]]; then
    bazel_arguments+=("--noshow_progress")
  else
    bazel_arguments+=("--test_output=${test_output}" "--local_test_jobs=1")
    if [[ "${test_output}" == "streamed" ]]; then
      bazel_arguments+=("--nocache_test_results" "--noshow_progress")
    fi
  fi
  if [[ -n "${compute_backend}" ]]; then
    case "${compute_backend}" in
      cuda | opencl | auto)
        export OMNI_BACKEND="${compute_backend}"
        ;;
      *)
        error "Invalid backend: ${compute_backend}. Supported values are auto, cuda, and opencl."
        exit 1
        ;;
    esac
  fi
  if [[ -n "${OMNI_BACKEND:-}" && "${is_model_streaming}" == false ]]; then
    bazel_arguments+=("--test_env=OMNI_BACKEND=${OMNI_BACKEND}")
  fi
  if [[ -n "${OMNI_PARALLEL_LINEAR:-}" && "${is_model_streaming}" == false ]]; then
    bazel_arguments+=("--test_env=OMNI_PARALLEL_LINEAR=${OMNI_PARALLEL_LINEAR}")
  fi

  if [[ -n "${test_filter}" && "${is_model_streaming}" == false ]]; then
    bazel_arguments+=("--test_filter=${test_filter}")
  fi

  if [[ "${is_keep_going_enabled}" == true ]]; then
    bazel_arguments+=("--keep_going")
  fi

  if [[ "${is_verbose_enabled}" == true ]]; then
    bazel_arguments+=("--subcommands")
  fi

  bazel_arguments+=("${target_list[@]}")

  if [[ -n "${test_filter}" && "${is_model_streaming}" == true ]]; then
    bazel_arguments+=("--" "--gtest_filter=${test_filter}")
  fi

  info "Running Omni-Runtime tests..."
  bazel "${bazel_arguments[@]}"
}

function main() {
  require_bazel
  ensure_cuda_environment
  parse_arguments "$@"
  run_tests
  success "All Omni-Runtime tests passed."
}

main "$@"
