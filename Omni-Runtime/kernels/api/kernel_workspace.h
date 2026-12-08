#pragma once

#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_map>

#include "Omni-Runtime/kernels/api/kernel_define.h"

namespace omni_runtime {
namespace kernels {
namespace api {

// Backend-agnostic scratch workspace arena for operators needing transient device memory
// (e.g. MoE expert grouping metadata, prefill accumulators, Q8 dequant staging).
// Eliminates ad-hoc per-operator static allocations and preserves stream-capture safety.
class KernelWorkspaceArena final : public WorkspaceProvider {
public:
  using AllocFn = bool (*)(const size_t size_bytes, backend::DeviceView *const view);
  using FreeFn = bool (*)(const backend::DeviceView &view);

  explicit KernelWorkspaceArena(const backend::BackendKind backend_kind, const AllocFn alloc_fn,
                                const FreeFn free_fn);
  ~KernelWorkspaceArena() override;

  KernelWorkspaceArena(const KernelWorkspaceArena &) = delete;
  KernelWorkspaceArena &operator=(const KernelWorkspaceArena &) = delete;

  bool AcquireWorkspace(const std::string &tag, const size_t required_bytes,
                        backend::DeviceView *const workspace) override;
  bool ReleaseAll() override;

  backend::BackendKind backend_kind() const {
    return backend_kind_;
  }

  size_t total_allocated_bytes() const;
  size_t entry_count() const;

  static KernelWorkspaceArena &DefaultCudaArena();

private:
  struct Entry final {
    backend::DeviceView view;
    size_t capacity_bytes = 0U;
  };

  backend::BackendKind backend_kind_ = backend::BackendKind::kAuto;
  AllocFn alloc_fn_ = nullptr;
  FreeFn free_fn_ = nullptr;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, Entry> entries_;
  size_t total_allocated_bytes_ = 0U;
};

} // namespace api
} // namespace kernels
} // namespace omni_runtime
