/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <climits>
#include <cuda_runtime.h>
#include <stdexcept>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {
using Tensor = tvm::ffi::TensorView;
constexpr int kThreads = 256;

__global__ void rotate_pairs(const float* table, const float* values, float* output, int count,
                             int heads, int pairs) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const int sequence = index / pairs / heads;
    const int pair = index % pairs;
    const auto* coefficients = table + 4 * (sequence * pairs + pair);
    const float x = values[2 * index];
    const float y = values[2 * index + 1];
    // The publisher materializes both FP32 products before the reduction.
    output[2 * index] = __fadd_rn(__fmul_rn(x, coefficients[0]), __fmul_rn(y, coefficients[1]));
    output[2 * index + 1] = __fadd_rn(__fmul_rn(x, coefficients[2]), __fmul_rn(y, coefficients[3]));
}

void validate(Tensor tensor, int device) {
    const auto dtype = tensor.dtype();
    if (tensor.device().device_type != kDLCUDA || tensor.device().device_id != device ||
        dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1 || !tensor.IsContiguous() ||
        !tensor.data_ptr() || tensor.byte_offset() != 0) {
        throw std::invalid_argument("Kandinsky 5 rotary expects contiguous FP32 CUDA tensors");
    }
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void rotary(Tensor table, Tensor values, Tensor output) {
    int device = -1;
    check_cuda(cudaGetDevice(&device));
    const auto c = table.shape();
    const auto x = values.shape();
    const auto y = output.shape();
    // Table is [1, S, 1, P, 2, 2] and values are [1, S, H, P, 1, 2].
    if (table.ndim() != 6 || values.ndim() != 6 || output.ndim() != 5 || c[0] != 1 || x[0] != 1 ||
        x[4] != 1 || x[5] != 2 || y[4] != 2 || c[1] != x[1] || c[2] != 1 || c[3] != x[3] ||
        c[4] != 2 || c[5] != 2) {
        throw std::invalid_argument("Kandinsky 5 rotary received incompatible tensor shapes");
    }
    int count = 1;
    for (int axis = 0; axis < 4; ++axis) {
        if (x[axis] != y[axis] || x[axis] <= 0 || x[axis] > INT_MAX / 4 / count) {
            throw std::invalid_argument("Kandinsky 5 rotary received an unsupported tensor extent");
        }
        count *= static_cast<int>(x[axis]);
    }
    validate(table, device);
    validate(values, device);
    validate(output, device);
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    rotate_pairs<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(table.data_ptr()), static_cast<const float*>(values.data_ptr()),
        static_cast<float*>(output.data_ptr()), count, static_cast<int>(x[2]),
        static_cast<int>(x[3]));
    check_cuda(cudaGetLastError());
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_rotary, rotary);
