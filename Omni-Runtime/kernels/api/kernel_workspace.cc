#include "Omni-Runtime/kernels/api/kernel_workspace.h"

#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace api {

KernelWorkspaceArena::KernelWorkspaceArena(const backend::BackendKind backend_kind,
                                           const AllocFn alloc_fn, const FreeFn free_fn)
    : backend_kind_(backend_kind), alloc_fn_(alloc_fn), free_fn_(free_fn) {
}

KernelWorkspaceArena::~KernelWorkspaceArena() {
  ReleaseAll();
}

bool KernelWorkspaceArena::AcquireWorkspace(const std::string &tag, const size_t required_bytes,
                                            backend::DeviceView *const workspace) {
  OMNI_RETURN_VAL_IF_LOG(tag.empty() || required_bytes == 0U || workspace == nullptr ||
                             alloc_fn_ == nullptr,
                         false, ERROR, "Invalid KernelWorkspaceArena::AcquireWorkspace arguments");
  const std::lock_guard<std::mutex> lock(mutex_);
  auto found = entries_.find(tag);
  if (found != entries_.end() && found->second.capacity_bytes >= required_bytes &&
      found->second.view.IsValid()) {
    *workspace = found->second.view;
    workspace->size_bytes = required_bytes;
    return true;
  }

  backend::DeviceView allocated;
  OMNI_RETURN_VAL_IF_LOG(!alloc_fn_(required_bytes, &allocated) || !allocated.IsValid(), false,
                         ERROR, "Failed to allocate workspace for tag: " << tag);

  if (found != entries_.end()) {
    if (free_fn_ != nullptr && found->second.view.IsValid()) {
      free_fn_(found->second.view);
    }
    if (total_allocated_bytes_ >= found->second.capacity_bytes) {
      total_allocated_bytes_ -= found->second.capacity_bytes;
    }
    found->second.view = allocated;
    found->second.capacity_bytes = required_bytes;
  } else {
    Entry entry;
    entry.view = allocated;
    entry.capacity_bytes = required_bytes;
    entries_.emplace(tag, entry);
  }
  total_allocated_bytes_ += required_bytes;
  *workspace = allocated;
  workspace->size_bytes = required_bytes;
  return true;
}

bool KernelWorkspaceArena::ReleaseAll() {
  const std::lock_guard<std::mutex> lock(mutex_);
  bool is_all_released = true;
  for (auto &[tag, entry] : entries_) {
    if (free_fn_ != nullptr && entry.view.IsValid()) {
      if (!free_fn_(entry.view)) {
        is_all_released = false;
      }
    }
  }
  entries_.clear();
  total_allocated_bytes_ = 0U;
  return is_all_released;
}

size_t KernelWorkspaceArena::total_allocated_bytes() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return total_allocated_bytes_;
}

size_t KernelWorkspaceArena::entry_count() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return entries_.size();
}

} // namespace api
} // namespace kernels
} // namespace omni_runtime
