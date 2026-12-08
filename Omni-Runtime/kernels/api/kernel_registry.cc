#include "Omni-Runtime/kernels/api/kernel_registry.h"

#include <algorithm>

#include "Omni-Runtime/utils/logger.h"

namespace omni_runtime {
namespace kernels {
namespace api {

KernelRegistry &KernelRegistry::Instance() {
  static KernelRegistry *const registry = new KernelRegistry();
  return *registry;
}

std::string KernelRegistry::MakeKey(const std::string &op_name,
                                    const backend::BackendKind backend_kind) {
  return std::to_string(static_cast<int>(backend_kind)) + ":" + op_name;
}

bool KernelRegistry::Register(const KernelDescriptor &descriptor) {
  OMNI_RETURN_VAL_IF_LOG(descriptor.op_name.empty() ||
                             descriptor.backend_kind == backend::BackendKind::kAuto,
                         false, ERROR, "Invalid KernelDescriptor registration");
  const std::lock_guard<std::mutex> lock(mutex_);
  const std::string key = MakeKey(descriptor.op_name, descriptor.backend_kind);
  descriptors_[key] = descriptor;
  return true;
}

bool KernelRegistry::HasOperator(const std::string &op_name,
                                 const backend::BackendKind backend_kind) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return descriptors_.contains(MakeKey(op_name, backend_kind));
}

bool KernelRegistry::SupportsDtype(const std::string &op_name,
                                   const backend::BackendKind backend_kind,
                                   const backend::ScalarType dtype) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = descriptors_.find(MakeKey(op_name, backend_kind));
  if (found == descriptors_.end()) {
    return false;
  }
  const auto &dtypes = found->second.supported_dtypes;
  return std::find(dtypes.begin(), dtypes.end(), dtype) != dtypes.end();
}

bool KernelRegistry::Find(const std::string &op_name, const backend::BackendKind backend_kind,
                          KernelDescriptor *const descriptor) const {
  OMNI_RETURN_VAL_IF(descriptor == nullptr, false);
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = descriptors_.find(MakeKey(op_name, backend_kind));
  if (found == descriptors_.end()) {
    return false;
  }
  *descriptor = found->second;
  return true;
}

bool KernelRegistry::ListByBackend(const backend::BackendKind backend_kind,
                                   std::vector<KernelDescriptor> *const descriptors) const {
  OMNI_RETURN_VAL_IF(descriptors == nullptr, false);
  descriptors->clear();
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto &[key, value] : descriptors_) {
    if (value.backend_kind == backend_kind) {
      descriptors->push_back(value);
    }
  }
  return true;
}

bool KernelRegistry::ListByFamily(const OpFamily op_family,
                                  std::vector<KernelDescriptor> *const descriptors) const {
  OMNI_RETURN_VAL_IF(descriptors == nullptr, false);
  descriptors->clear();
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const auto &[key, value] : descriptors_) {
    if (value.op_family == op_family) {
      descriptors->push_back(value);
    }
  }
  return true;
}

bool KernelRegistry::Clear() {
  const std::lock_guard<std::mutex> lock(mutex_);
  descriptors_.clear();
  return true;
}

size_t KernelRegistry::Count() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return descriptors_.size();
}

KernelRegistrar::KernelRegistrar(const KernelDescriptor &descriptor) {
  KernelRegistry::Instance().Register(descriptor);
}

} // namespace api
} // namespace kernels
} // namespace omni_runtime
