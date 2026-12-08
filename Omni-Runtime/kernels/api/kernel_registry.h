#pragma once

#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/kernels/api/kernel_define.h"

namespace omni_runtime {
namespace kernels {
namespace api {

// Decentralized runtime operator registry decoupling operator capability discovery
// from monolithic backend switch/variant tables.
class KernelRegistry final {
public:
  static KernelRegistry &Instance();

  bool Register(const KernelDescriptor &descriptor);
  bool HasOperator(const std::string &op_name, const backend::BackendKind backend_kind) const;
  bool SupportsDtype(const std::string &op_name, const backend::BackendKind backend_kind,
                     const backend::ScalarType dtype) const;
  bool Find(const std::string &op_name, const backend::BackendKind backend_kind,
            KernelDescriptor *const descriptor) const;
  bool ListByBackend(const backend::BackendKind backend_kind,
                     std::vector<KernelDescriptor> *const descriptors) const;
  bool ListByFamily(const OpFamily op_family,
                    std::vector<KernelDescriptor> *const descriptors) const;
  bool Clear();
  size_t Count() const;

private:
  static std::string MakeKey(const std::string &op_name, const backend::BackendKind backend_kind);

  mutable std::mutex mutex_;
  std::unordered_map<std::string, KernelDescriptor> descriptors_;
};

class KernelRegistrar final {
public:
  explicit KernelRegistrar(const KernelDescriptor &descriptor);
};

} // namespace api
} // namespace kernels
} // namespace omni_runtime
