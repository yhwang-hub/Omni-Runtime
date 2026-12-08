# Omni-Runtime 多后端算子库架构设计（`Omni-Runtime/kernels`）

本文档说明 `Omni-Runtime/kernels` 作为多后端（CUDA / OpenCL 及未来可扩展的 Vulkan、Metal、ROCm、Ascend、CPU）大模型推理算子库的分层架构、核心抽象、公共微内核原语、显存治理协议与 Bazel 模块化构建方式。

---

## 一、四层模块化架构

```text
Omni-Runtime/kernels/
├── BUILD.bazel                       # 含 disable_cuda config_setting + 分层聚合目标
├── api/                              # Layer 1：纯 C++20 后端无关核心 API（零 CUDA/OpenCL 依赖）
│   ├── kernel_define.h               # OpFamily、DeviceCapabilities、KernelDescriptor、WorkspaceProvider、KernelContext
│   ├── kernel_workspace.h/.cc        # KernelWorkspaceArena（命名设备临时显存池）
│   ├── cuda_workspace.cc             # CUDA 流捕获安全 WorkspaceArena 实现（独立编译单元）
│   ├── kernel_registry.h/.cc         # KernelRegistry / KernelRegistrar（去中心化能力注册与查询）
│   └── kernel_api_test.cc            # 纯 CPU 单测（覆盖 Workspace、Registry 与 CPU Golden Reference）
├── common/                           # Layer 2：分后端公共微内核原语库
│   ├── cuda/                         # kernel_type_utils.h + cuda_primitives.cuh (SM120 LoadStreamingU128、FP4/FP8 解码)
│   ├── opencl/                       # opencl_common.cl + opencl_mma.cl
│   └── cpu/                          # reference_ops.h（纯 FP32 Golden Reference：RmsNorm/SwiGLU/Softmax/Linear）
├── backends/                         # Layer 3：各后端独立编译单元与 O(1) 运行时分发器
│   ├── cuda/                         # cuda_kernel_runtime.h + cuda_dispatch.{h,cc} + 7 个按家族拆分的 register_*.cc
│   └── opencl/                       # opencl_kernel_runtime.h + opencl_dispatch.{h,cc} + 4 个 register_*.cc（零 CUDA 依赖）
└── ops/                              # Layer 4：10 个按算子家族组织的 Bazel 独立子包（各含 BUILD.bazel + <family>_test）
    ├── attention/                    # flash_attention{,_v2,_v4}, gqa_attention, mha, qsa, gated_attention
    ├── linear/                       # matmul, quantized, fp8, fp8_gemm, fused_ffn
    ├── moe/                          # moe_kernel
    ├── norm/                         # layernorm, adarms, hyper_connection
    ├── ssm/                          # delta_net, ple
    ├── speculative/                  # dspine, dflash2
    ├── elementwise/                  # add, argmax, gated_add, swiglu, flow_step
    ├── position/                     # mrope
    ├── memory/                       # embedding, kv_cache
    └── vision/                       # image, vision_encoder
```

---

## 二、核心设计要点

### 1. 后端解耦（Backend-Agnostic API）
- `Omni-Runtime/kernels/api/` 仅依赖 `//Omni-Runtime/backend:device_define` 与 `//Omni-Runtime/utils:utils`，**不引入任何 `<cuda*.h>` 或 OpenCL 头文件**。
- 原先强耦合 CUDA 的 `kernel_runtime.h` 已拆分为：
  - `opencl_kernel_runtime.h`：纯 OpenCL 算子声明与能力查询，可在无 CUDA 环境下独立编译；
  - `cuda_kernel_runtime.h`：承载 `CudaOperator<T, Op>`、`CudaKernelRuntime` 及 NVRTC 模板实例化工具；
  - `kernel_runtime.h`：保持向后兼容，支持通过 `-DOMNI_KERNELS_NO_CUDA` 彻底屏蔽 CUDA 头文件。

### 2. 统一 Workspace 显存治理（`WorkspaceProvider` / `KernelWorkspaceArena`）
- 算子执行期间所需的瞬态设备显存（如 MoE 分组元数据 `moe_verify_meta`、`moe_prefill_meta` 与 Prefill FP32 累加缓冲 `moe_prefill_accum`）统一通过 `KernelWorkspaceArena::AcquireWorkspace(tag, required_bytes, &view)` 申请与复用。
- **优势**：
  - 彻底消除了算子头文件内散落的 `static CUdeviceptr`、`cuMemAlloc` 与 `static std::mutex`；
  - 支持按需扩容、显存字节统计（`total_allocated_bytes()`）与统一释放（`ReleaseAll()`）；
  - CUDA 实现位于独立的 `api/cuda_workspace.cc`，在 CUDA Graph Stream Capture 下自动切换 `CU_STREAM_CAPTURE_MODE_RELAXED` 保证图捕获安全。

### 3. 去中心化算子注册与 O(1) 运行时分发（`KernelRegistry` + `CudaDispatcher` / `OpenCLDispatcher`）
- `backends/cuda/cuda_dispatch.{h,cc}` 与 `backends/opencl/opencl_dispatch.{h,cc}` 将全部 62 个算子按家族拆分为 **7 个 CUDA + 4 个 OpenCL 独立 `.cc` 注册单元** 并行编译。
- 运行时分发采用 `operation.index()` 直接索引函数指针数组（O(1)、无哈希开销、零延迟退化），同时将全部算子元信息（`op_name`、`OpFamily`、`BackendKind`、`supported_dtypes`）注册进 `KernelRegistry::Instance()`。
- `backend_cuda_compute.cc` 与 `backend_opencl.cc` 已彻底移除对全量聚合头 `cuda_compute_runtime.h` / `opencl_compute_runtime.h` 的依赖，新增算子不再触发核心后端文件全量重编译。

### 4. CUDA 公共微内核原语与 CPU Golden Reference（`common/{cuda,opencl,cpu}/`）
- `common/cuda/cuda_primitives.cuh` 统一收拢 `LoadStreamingU128` / `LoadStreamingU32`、`WarpReduceSumFull`、`DecodeFp4E2M1Double`、`DecodeFp8E4M3ScaleHalf`；
- `common/opencl/` 存放 `opencl_common.cl` 与 `opencl_mma.cl`；
- `common/cpu/reference_ops.h` 提供纯 FP32 的 `RmsNorm`、`SwiGLU`、`Softmax`、`Linear` 作为跨后端 Golden Truth。

### 5. Bazel 独立子包与条件编译（`--define=enable_cuda=false`）
- 10 个算子家族均拥有独立的 `ops/<family>/BUILD.bazel` 与独立测试目标（如 `//Omni-Runtime/kernels/ops/moe:moe_test`）；
- `:opencl_dispatcher` 与 `:kernel_api` **零 `@local_cuda` 依赖**，支持在无 CUDA 环境下通过 `bazel build --define=enable_cuda=false //Omni-Runtime/kernels:opencl_dispatcher //Omni-Runtime/kernels:kernel_api` 秒级独立编译。

---

## 三、扩展新算子与新后端的规范

1. **新增算子**：
   - 在 `Omni-Runtime/kernels/<name>_kernel/` 下遵循 5 文件规范（`.cuh`、`_cuda_runtime.h`、`.cl`、`_opencl_runtime.h`、`_kernel_runtime_test.cc`）；
   - CUDA 侧优先复用 `common/cuda_primitives.cuh` 与 `common/kernel_type_utils.h`，需要临时显存时通过 `KernelWorkspaceArena::DefaultCudaArena()` 获取，禁止在头文件中直接写 `static CUdeviceptr` / `cuMemAlloc`；
   - OpenCL 侧直接 `#include "kernels/opencl_kernel_runtime.h"`，不引入任何 CUDA 头文件；
   - 将目录归入 `kernels/BUILD.bazel` 对应的算子家族 `filegroup`。
2. **接入新硬件后端（如 Vulkan / Metal / ROCm / CPU）**：
   - 新增 `<backend>_kernel_runtime.h` 定义对应的 `Operator` 模板与 `DeviceCapabilities`；
   - 新增 `api/<backend>_workspace.cc` 注册该后端的 `KernelWorkspaceArena` 分配器；
   - 按需实现热点算子并通过 `KernelRegistrar` 注册能力，未覆盖算子可由框架层依据 `KernelRegistry::HasOperator` 回退至通用实现。

---

## 四、验证命令

```bash
# 快速验证后端无关的算子库核心 API（零 GPU 依赖）
./script/run_test.sh --target //Omni-Runtime/kernels:kernel_api_test --test-output all

# 全量清理编译与四模型端到端回归
bazel clean
./script/build.sh
./script/run_test.sh --target //example:qwen3_vl_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_nvfp4_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_fp8_inference_test --test-output all
./script/run_test.sh --target //example:qwen4_35B_A3B_nvfp4_inference_test --test-output all
```
