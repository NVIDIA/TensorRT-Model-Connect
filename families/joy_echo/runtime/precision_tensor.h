/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <climits>
#include <cuda_runtime.h>
#include <stdexcept>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

namespace trtmc::joy_echo {
using Tensor = tvm::ffi::TensorView;

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

inline int fp32_volume(Tensor tensor) {
    const auto dtype = tensor.dtype();
    if (tensor.ndim() > 8 || tensor.device().device_type != kDLCUDA || dtype.code != kDLFloat ||
        dtype.bits != 32 || dtype.lanes != 1 || !tensor.IsContiguous() || !tensor.data_ptr() ||
        tensor.byte_offset() != 0)
        throw std::invalid_argument("Joy Echo requires contiguous FP32 CUDA tensors");
    int count = 1;
    for (int axis = 0; axis < tensor.ndim(); ++axis) {
        const auto size = tensor.shape()[axis];
        if (size <= 0 || size > INT_MAX / count)
            throw std::invalid_argument("Joy Echo tensor volume is unsupported");
        count *= static_cast<int>(size);
    }
    return count;
}

inline void require_same_shape(Tensor input, Tensor output) {
    if (fp32_volume(input) != fp32_volume(output) || input.ndim() != output.ndim())
        throw std::invalid_argument("Joy Echo output shape differs from its input");
    for (int axis = 0; axis < input.ndim(); ++axis)
        if (input.shape()[axis] != output.shape()[axis])
            throw std::invalid_argument("Joy Echo output shape differs from its input");
}

inline cudaStream_t stream_for_device(int device) {
    return reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
}
} // namespace trtmc::joy_echo
