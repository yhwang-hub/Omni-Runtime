#pragma once

#include "Omni-Runtime/kernels/api/kernel_define.h"
#include "Omni-Runtime/kernels/backends/opencl/opencl_kernel_runtime.h"

#if !defined(OMNI_KERNELS_NO_CUDA)
#include "Omni-Runtime/kernels/backends/cuda/cuda_kernel_runtime.h"
#endif
