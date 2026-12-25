/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "precision_tensor.h"

#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <tvm/ffi/function.h>
#include <unordered_map>

namespace {
using trtmc::joy_echo::check_cuda;
using trtmc::joy_echo::fp32_volume;
using trtmc::joy_echo::require_same_shape;
using trtmc::joy_echo::stream_for_device;
using trtmc::joy_echo::Tensor;

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Joy Echo cuBLAS projection failed with status " +
                                 std::to_string(status));
}

struct Handle {
    cublasHandle_t blas{};
    Handle() { check(cublasCreate(&blas)); }
    ~Handle() { cublasDestroy(blas); }
};

__global__ void initialize_bias(float* output, const float* bias, int width, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = bias[i % width];
}

void project(Tensor x, Tensor weight, const Tensor* bias, Tensor workspace, Tensor result) {
    if (x.ndim() == 0 || weight.ndim() != 2 || (bias && bias->ndim() != 1) ||
        result.ndim() != x.ndim())
        throw std::invalid_argument("Joy Echo linear received an invalid rank");
    const int count = fp32_volume(result);
    const int elements = fp32_volume(x);
    fp32_volume(weight);
    if (bias)
        fp32_volume(*bias);
    if (workspace.ndim() != 1 || workspace.shape()[0] < (32 << 20))
        throw std::invalid_argument("Joy Echo projection requires 32 MiB of cuBLAS workspace");
    const int inputs = weight.shape()[1];
    const int outputs = weight.shape()[0];
    if (inputs != x.shape()[x.ndim() - 1] || outputs != result.shape()[x.ndim() - 1] ||
        (bias && outputs != bias->shape()[0]))
        throw std::invalid_argument("Joy Echo linear received an invalid shape");
    for (int i = 0; i < x.ndim() - 1; ++i) {
        if (result.shape()[i] != x.shape()[i])
            throw std::invalid_argument("Joy Echo linear received an invalid batch shape");
    }
    const int rows = elements / inputs;
    const int device = x.device().device_id;
    auto stream = stream_for_device(device);
    static thread_local std::unordered_map<int, Handle> handles;
    auto& handle = handles.try_emplace(device).first->second;
    check(cublasSetStream(handle.blas, stream));
    // A fixed workspace keeps the narrow projections on the same FP32 algorithms
    // as the reference, even when TensorRT changes the execution stream.
    check(cublasSetWorkspace(handle.blas, workspace.data_ptr(), workspace.shape()[0]));
    float* output = static_cast<float*>(result.data_ptr());
    if (bias) {
        initialize_bias<<<(count + 255) / 256, 256, 0, stream>>>(
            output, static_cast<const float*>(bias->data_ptr()), outputs, count);
        check_cuda(cudaGetLastError());
    }
    constexpr float one = 1.F;
    const float beta = bias ? 1.F : 0.F;
    check(cublasSgemm(handle.blas, CUBLAS_OP_T, CUBLAS_OP_N, outputs, rows, inputs, &one,
                      static_cast<const float*>(weight.data_ptr()), inputs,
                      static_cast<const float*>(x.data_ptr()), inputs, &beta, output, outputs));
}

void linear(Tensor x, Tensor weight, Tensor bias, Tensor workspace, Tensor result) {
    project(x, weight, &bias, workspace, result);
}

void biasless_linear(Tensor x, Tensor weight, Tensor workspace, Tensor result) {
    project(x, weight, nullptr, workspace, result);
}

__global__ void gelu_kernel(const float* source, float* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    constexpr float beta = M_SQRT2 * M_2_SQRTPI * 0.5F;
    constexpr float kappa = 0.044715F;
    const float value = source[index];
    const float cube = value * value * value;
    const float inner = beta * (value + kappa * cube);
    output[index] = 0.5F * value * (1.0F + tanhf(inner));
}

void gelu(Tensor input, Tensor output) {
    require_same_shape(input, output);
    const int count = fp32_volume(input);
    gelu_kernel<<<(count + 255) / 256, 256, 0, stream_for_device(input.device().device_id)>>>(
        static_cast<const float*>(input.data_ptr()), static_cast<float*>(output.data_ptr()), count);
    check_cuda(cudaGetLastError());
}

__global__ void rope_kernel(const float* source, const float* cosines, const float* sines,
                            float* output, int count, int heads, int sequence, int half) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const int channel = index % half;
    const int head = index / half % heads;
    const int token = index / (half * heads) % sequence;
    const int batch = index / (half * heads * sequence);
    const int offset = ((batch * heads + head) * sequence + token) * half + channel;
    const int first = ((batch * sequence + token) * heads + head) * 2 * half + channel;
    const int second = first + half;
    const float a = source[first], b = source[second], cos = cosines[offset], sin = sines[offset];
    output[first] = fmaf(-sin, b, __fmul_rn(a, cos));
    output[second] = fmaf(sin, a, __fmul_rn(b, cos));
}

void rotary(Tensor input, Tensor cos, Tensor sin, Tensor output) {
    require_same_shape(input, output);
    require_same_shape(cos, sin);
    const int count = fp32_volume(cos);
    if (input.ndim() != 3 || cos.ndim() != 4 || input.shape()[0] != cos.shape()[0] ||
        input.shape()[1] != cos.shape()[2] ||
        input.shape()[2] != 2 * cos.shape()[1] * cos.shape()[3])
        throw std::invalid_argument("Joy Echo rotary shapes are incompatible");
    const int heads = cos.shape()[1], sequence = cos.shape()[2], half = cos.shape()[3];
    rope_kernel<<<(count + 255) / 256, 256, 0, stream_for_device(input.device().device_id)>>>(
        static_cast<const float*>(input.data_ptr()), static_cast<const float*>(cos.data_ptr()),
        static_cast<const float*>(sin.data_ptr()), static_cast<float*>(output.data_ptr()), count,
        heads, sequence, half);
    check_cuda(cudaGetLastError());
}

__global__ void gemma_norm_kernel(const float* source, const float* weight, float* output, int rows,
                                  int width, float epsilon) {
    const int row = 4 * blockIdx.x + threadIdx.x / 32;
    if (row >= rows)
        return;
    const int lane = threadIdx.x % 32;
    source += static_cast<size_t>(row) * width;
    output += static_cast<size_t>(row) * width;
    // Accumulate groups of four before the warp reduction, as in PyTorch.
    float sums[4]{};
    for (int column = lane * 4; column < width; column += 128) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sums[i] = __fadd_rn(sums[i], __fmul_rn(source[column + i], source[column + i]));
    }
    float total = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    for (int offset = 16; offset != 0; offset /= 2)
        total += __shfl_down_sync(0xffffffff, total, offset);
    total = __shfl_sync(0xffffffff, total, 0);
    const float inverse = rsqrtf(__fadd_rn(__fmul_rn(total, 1.F / width), epsilon));
    for (int column = lane; column < width; column += 32)
        output[column] = (source[column] * inverse) * (1.F + weight[column]);
}

void gemma_norm(Tensor input, Tensor weight, Tensor output, double eps) {
    require_same_shape(input, output);
    if (input.ndim() == 0 || weight.ndim() != 1 || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("Joy Echo Gemma normalization arguments are invalid");
    const int width = input.shape()[input.ndim() - 1];
    if (width % 128 || fp32_volume(weight) != width)
        throw std::invalid_argument("Joy Echo Gemma normalization width is unsupported");
    const int rows = fp32_volume(input) / width;
    gemma_norm_kernel<<<(rows + 3) / 4, 128, 0, stream_for_device(input.device().device_id)>>>(
        static_cast<const float*>(input.data_ptr()), static_cast<const float*>(weight.data_ptr()),
        static_cast<float*>(output.data_ptr()), rows, width, static_cast<float>(eps));
    check_cuda(cudaGetLastError());
}

__global__ void feature_norm_kernel(const float* input, float* output, int reduction_rows) {
    constexpr int channels = 3840, layers = 49;
    const int lane = 32 * blockIdx.x + threadIdx.x;
    const int y = threadIdx.y;
    __shared__ float shared[16][32];
    const size_t base = static_cast<size_t>(lane / layers) * channels * layers + lane % layers;
    float sums[4]{};
    if (lane < reduction_rows) {
        for (int channel = y; channel < channels; channel += 64) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float value = input[base + (channel + 16 * i) * layers];
                sums[i] = __fadd_rn(sums[i], __fmul_rn(value, value));
            }
        }
    }
    float total = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    shared[y][threadIdx.x] = total;
    for (int offset = 8; offset > 0; offset /= 2) {
        __syncthreads();
        if (y < offset) {
            total += shared[y + offset][threadIdx.x];
            shared[y][threadIdx.x] = total;
        }
    }
    __syncthreads();
    if (lane < reduction_rows) {
        const float inverse = rsqrtf(__fadd_rn(shared[0][threadIdx.x] * (1.F / channels), 1.0e-6F));
        for (int channel = y; channel < channels; channel += 16) {
            const size_t offset = base + channel * layers;
            output[offset] = input[offset] * inverse;
        }
    }
}

void feature_norm(Tensor input, Tensor output) {
    require_same_shape(input, output);
    if (input.ndim() != 4 || input.shape()[2] != 3840 || input.shape()[3] != 49)
        throw std::invalid_argument(
            "Joy Echo feature normalization requires 3840 channels and 49 layers");
    const int rows = input.shape()[0] * input.shape()[1] * input.shape()[3];
    feature_norm_kernel<<<(rows + 31) / 32, dim3(32, 16), 0,
                          stream_for_device(input.device().device_id)>>>(
        static_cast<const float*>(input.data_ptr()), static_cast<float*>(output.data_ptr()), rows);
    check_cuda(cudaGetLastError());
}

struct Moments {
    float mean;
    float variance_sum;
    float count;
};

__device__ Moments merge_moments(Moments first, Moments second) {
    const float count = first.count + second.count;
    const float reciprocal = 1.F / count;
    const float first_fraction = first.count * reciprocal;
    const float second_fraction = second.count * reciprocal;
    const float difference = second.mean - first.mean;
    const float mean = first_fraction * first.mean + second_fraction * second.mean;
    const float variance_sum = first.variance_sum + second.variance_sum +
                               difference * difference * first.count * second_fraction;
    return {mean, variance_sum, count};
}

__global__ void layer_norm_kernel(const float* input, float* output, int width, float epsilon) {
    constexpr int threads = 128;
    input += static_cast<size_t>(blockIdx.x) * width;
    output += static_cast<size_t>(blockIdx.x) * width;
    const int lane = threadIdx.x;
    const int warp = lane / 32;
    Moments local{};
    for (int offset = lane * 4; offset < width; offset += threads * 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float value = input[offset + i];
            ++local.count;
            const float difference = value - local.mean;
            local.mean += difference * (1.F / local.count);
            local.variance_sum += difference * (value - local.mean);
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        const Moments other{__shfl_down_sync(0xffffffff, local.mean, offset),
                            __shfl_down_sync(0xffffffff, local.variance_sum, offset),
                            __shfl_down_sync(0xffffffff, local.count, offset)};
        local = merge_moments(other, local);
    }
    __shared__ Moments partial[4];
    if (lane % 32 == 0)
        partial[warp] = local;
    __syncthreads();
    if (lane == 0) {
        // Match the reference CUDA LayerNorm's Welford combine order.
        partial[0] = merge_moments(merge_moments(partial[3], partial[1]),
                                   merge_moments(partial[2], partial[0]));
    }
    __syncthreads();
    const float inverse = rsqrtf(partial[0].variance_sum / width + epsilon);
    for (int index = lane; index < width; index += threads)
        output[index] = (input[index] - partial[0].mean) * inverse;
}

void layer_norm(Tensor input, Tensor output, double epsilon) {
    require_same_shape(input, output);
    if (input.ndim() == 0 || !std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("Joy Echo layer normalization arguments are invalid");
    const int width = input.shape()[input.ndim() - 1];
    if (width % 512)
        throw std::invalid_argument("Joy Echo layer normalization width is unsupported");
    const int rows = fp32_volume(input) / width;
    layer_norm_kernel<<<rows, 128, 0, stream_for_device(input.device().device_id)>>>(
        static_cast<const float*>(input.data_ptr()), static_cast<float*>(output.data_ptr()), width,
        static_cast<float>(epsilon));
    check_cuda(cudaGetLastError());
}

struct Broadcast {
    int rank{};
    int shape[8]{};
    int left[8]{};
    int right[8]{};
};

__global__ void elementwise_kernel(const float* left, const float* right, float* output, int count,
                                   Broadcast shape, int op) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    if (op == 3) {
        output[index] = 1.F / (1.F + expf(-left[index]));
        return;
    }
    int a = 0, b = 0, rest = index;
    for (int axis = shape.rank - 1; axis >= 0; --axis) {
        const int coordinate = rest % shape.shape[axis];
        rest /= shape.shape[axis];
        a += coordinate * shape.left[axis];
        b += coordinate * shape.right[axis];
    }
    if (op == 0)
        output[index] = __fadd_rn(left[a], right[b]);
    else if (op == 1)
        output[index] = __fsub_rn(left[a], right[b]);
    else
        output[index] = __fmul_rn(left[a], right[b]);
}

void elementwise(Tensor left, Tensor right, Tensor output, int64_t operation) {
    const int count = fp32_volume(output);
    fp32_volume(left);
    fp32_volume(right);
    if (operation < 0 || operation > 3)
        throw std::invalid_argument("Unsupported Joy Echo pointwise operation");
    if (operation == 3)
        require_same_shape(left, output);
    Broadcast spec;
    spec.rank = output.ndim();
    if (spec.rank > 8 || left.ndim() > spec.rank || right.ndim() > spec.rank)
        throw std::invalid_argument("Joy Echo pointwise operation received an invalid rank");
    int l_stride = 1, r_stride = 1;
    for (int axis = spec.rank - 1; axis >= 0; --axis) {
        const int l = axis - spec.rank + left.ndim();
        const int r = axis - spec.rank + right.ndim();
        const int l_size = l >= 0 ? left.shape()[l] : 1;
        const int r_size = r >= 0 ? right.shape()[r] : 1;
        spec.shape[axis] = output.shape()[axis];
        if ((l_size != 1 && l_size != spec.shape[axis]) ||
            (r_size != 1 && r_size != spec.shape[axis]))
            throw std::invalid_argument("Joy Echo pointwise input cannot broadcast to its output");
        spec.left[axis] = l_size == 1 ? 0 : l_stride;
        spec.right[axis] = r_size == 1 ? 0 : r_stride;
        l_stride *= l_size;
        r_stride *= r_size;
    }
    elementwise_kernel<<<(count + 255) / 256, 256, 0,
                         stream_for_device(output.device().device_id)>>>(
        static_cast<const float*>(left.data_ptr()), static_cast<const float*>(right.data_ptr()),
        static_cast<float*>(output.data_ptr()), count, spec, static_cast<int>(operation));
    check_cuda(cudaGetLastError());
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_linear_fp32, linear);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_linear_biasless_fp32, biasless_linear);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_gelu_fp32, gelu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_rotary_fp32, rotary);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_gemma_norm_fp32, gemma_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_feature_norm_fp32, feature_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_layer_norm_fp32, layer_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_pointwise_fp32, elementwise);
