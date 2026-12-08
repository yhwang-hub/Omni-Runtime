#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "Omni-Runtime/backend/backend_define.h"

namespace omni_runtime {
namespace kernels {
namespace api {

enum class OpFamily : uint8_t {
  kUnknown = 0,
  kAttention = 1,
  kLinear = 2,
  kMoe = 3,
  kNormalization = 4,
  kSsm = 5,
  kSpeculative = 6,
  kElementwise = 7,
  kVision = 8,
  kPosition = 9,
  kMemory = 10,
};

struct DeviceCapabilities final {
  backend::BackendKind backend_kind = backend::BackendKind::kAuto;
  int32_t sm_arch = 0;
  int32_t multiprocessor_count = 0;
  int32_t subgroup_size = 0;
  bool has_tensor_mma = false;
  bool has_sm120 = false;
  bool has_fp16 = false;
  bool has_bf16 = false;
};

struct KernelDescriptor final {
  std::string op_name;
  OpFamily op_family = OpFamily::kUnknown;
  backend::BackendKind backend_kind = backend::BackendKind::kAuto;
  std::vector<backend::ScalarType> supported_dtypes;
  bool is_graph_capture_safe = true;
};

class WorkspaceProvider {
public:
  virtual ~WorkspaceProvider() = default;

  virtual bool AcquireWorkspace(const std::string &tag, const size_t required_bytes,
                                backend::DeviceView *const workspace) = 0;
  virtual bool ReleaseAll() = 0;
};

struct KernelContext final {
  DeviceCapabilities capabilities;
  void *stream = nullptr;
  WorkspaceProvider *workspace_provider = nullptr;
};

} // namespace api
} // namespace kernels
} // namespace omni_runtime
