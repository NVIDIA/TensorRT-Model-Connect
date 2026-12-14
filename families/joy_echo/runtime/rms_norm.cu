/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <climits>
#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {
using Tensor = tvm::ffi::TensorView;
constexpr int kWarpSize = 32;
constexpr int kThreads = 4 * kWarpSize;
constexpr int kValuesPerVector = 4;

// Preserve the FP32 accumulation order of PyTorch's fused RMSNorm for the
// aligned, contiguous rows in the fixed Echo denoiser profile.
__global__ void normalize_rows(const float* input, const float* weight, float* output, int width,
                               float epsilon) {
    const auto row = static_cast<size_t>(blockIdx.x) * width;
    const int lane = threadIdx.x;
    float partial = 0.0F;
    for (int column = lane * kValuesPerVector; column < width;
         column += kThreads * kValuesPerVector) {
#pragma unroll
        for (int i = 0; i < kValuesPerVector; ++i) {
            const float value = input[row + column + i];
            partial = fmaf(value, value, partial);
        }
    }
    for (int offset = kWarpSize / 2; offset != 0; offset /= 2)
        partial += __shfl_down_sync(0xffffffff, partial, offset);

    __shared__ float warp_sums[kThreads / kWarpSize];
    if (lane % kWarpSize == 0)
        warp_sums[lane / kWarpSize] = partial;
    __syncthreads();
    const float total = (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);
    const float inverse_rms = rsqrtf(total / static_cast<float>(width) + epsilon);
    for (int column = lane; column < width; column += kThreads)
        output[row + column] = (input[row + column] * inverse_rms) * weight[column];
}

int validate(Tensor tensor, int device) {
    const auto dtype = tensor.dtype();
    if (tensor.ndim() < 1 || tensor.ndim() > 8 || tensor.device().device_type != kDLCUDA ||
        tensor.device().device_id != device || dtype.code != kDLFloat || dtype.bits != 32 ||
        dtype.lanes != 1 || !tensor.IsContiguous() || !tensor.data_ptr() ||
        tensor.byte_offset() != 0)
        throw std::invalid_argument("Joy Echo RMSNorm expects contiguous FP32 CUDA tensors");
    int volume = 1;
    for (int axis = 0; axis < tensor.ndim(); ++axis) {
        const auto extent = tensor.shape()[axis];
        if (extent <= 0 || extent > INT_MAX / volume)
            throw std::invalid_argument("Joy Echo RMSNorm tensor has an unsupported shape");
        volume *= static_cast<int>(extent);
    }
    return volume;
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void rms_norm(Tensor input, Tensor weight, Tensor output, double epsilon) {
    int device = -1;
    check_cuda(cudaGetDevice(&device));
    const int count = validate(input, device);
    const int width = static_cast<int>(input.shape()[input.ndim() - 1]);
    const float eps = static_cast<float>(epsilon);
    if (validate(weight, device) != width || weight.ndim() != 1 ||
        validate(output, device) != count || input.ndim() != output.ndim() ||
        width % kValuesPerVector != 0 || !std::isfinite(eps) || eps <= 0.0F)
        throw std::invalid_argument("Joy Echo RMSNorm width, shape, or epsilon is invalid");
    for (int axis = 0; axis < input.ndim(); ++axis)
        if (output.shape()[axis] != input.shape()[axis])
            throw std::invalid_argument("Joy Echo RMSNorm output shape differs from its input");

    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    normalize_rows<<<count / width, kThreads, 0, stream>>>(
        static_cast<const float*>(input.data_ptr()), static_cast<const float*>(weight.data_ptr()),
        static_cast<float*>(output.data_ptr()), width, eps);
    check_cuda(cudaGetLastError());
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_rms_norm, rms_norm);
