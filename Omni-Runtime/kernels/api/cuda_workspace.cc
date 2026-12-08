#include "Omni-Runtime/kernels/api/kernel_workspace.h"

#include <cuda.h>

#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace api {
namespace {

bool AllocateCudaWorkspace(const size_t size_bytes, backend::DeviceView *const view) {
  OMNI_RETURN_VAL_IF(size_bytes == 0U || view == nullptr, false);
  CUcontext current_ctx = nullptr;
  OMNI_RETURN_VAL_IF(cuCtxGetCurrent(&current_ctx) != CUDA_SUCCESS || current_ctx == nullptr,
                     false);
  CUstreamCaptureMode capture_mode = CU_STREAM_CAPTURE_MODE_RELAXED;
  const bool is_exchanged = cuThreadExchangeStreamCaptureMode(&capture_mode) == CUDA_SUCCESS;
  CUdeviceptr allocated = 0U;
  const CUresult status = cuMemAlloc(&allocated, size_bytes);
  if (is_exchanged) {
    cuThreadExchangeStreamCaptureMode(&capture_mode);
  }
  OMNI_RETURN_VAL_IF_LOG(status != CUDA_SUCCESS || allocated == 0U, false, ERROR,
                         "CUDA workspace allocation failed for bytes=" << size_bytes);
  view->data = reinterpret_cast<void *>(allocated);
  view->offset_bytes = 0U;
  view->size_bytes = size_bytes;
  view->backend_kind = backend::BackendKind::kCuda;
  return true;
}

bool FreeCudaWorkspace(const backend::DeviceView &view) {
  OMNI_RETURN_VAL_IF(!view.IsValid(), true);
  CUcontext current_ctx = nullptr;
  if (cuCtxGetCurrent(&current_ctx) != CUDA_SUCCESS || current_ctx == nullptr) {
    return true;
  }
  return cuMemFree(reinterpret_cast<CUdeviceptr>(view.data)) == CUDA_SUCCESS;
}

} // namespace

KernelWorkspaceArena &KernelWorkspaceArena::DefaultCudaArena() {
  static KernelWorkspaceArena *const arena = new KernelWorkspaceArena(
      backend::BackendKind::kCuda, &AllocateCudaWorkspace, &FreeCudaWorkspace);
  return *arena;
}

} // namespace api
} // namespace kernels
} // namespace omni_runtime
