/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {
__global__ void gemma_norm(const float* input, const float* weight, float* output, int width) {
    __shared__ double sums[256];
    const auto row = static_cast<std::size_t>(blockIdx.x) * width;
    double sum = 0.0;
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        const double value = input[row + column];
        sum = __dadd_rn(sum, __dmul_rn(value, value));
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            sums[threadIdx.x] = __dadd_rn(sums[threadIdx.x], sums[threadIdx.x + stride]);
        __syncthreads();
    }
    const double variance = __ddiv_rn(sums[0], static_cast<double>(width));
    const double inverse = __ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(variance, 1e-6)));
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        const double normalized = __dmul_rn(static_cast<double>(input[row + column]), inverse);
        const double scaled =
            __dmul_rn(normalized, __dadd_rn(1.0, static_cast<double>(weight[column])));
        output[row + column] = __bfloat162float(__float2bfloat16_rn(__double2float_rn(scaled)));
    }
}

void run(tvm::ffi::TensorView input, tvm::ffi::TensorView weight, tvm::ffi::TensorView output) {
    for (const auto& tensor : {input, weight, output}) {
        const auto dtype = tensor.dtype();
        if (!tensor.IsContiguous() || tensor.device().device_type != kDLCUDA ||
            tensor.device().device_id != input.device().device_id || dtype.code != kDLFloat ||
            dtype.bits != 32 || dtype.lanes != 1)
            TVM_FFI_THROW(ValueError)
                << "minimax_m3 normalization requires contiguous CUDA FP32 tensors";
    }
    if ((input.ndim() != 2 && input.ndim() != 3) || weight.ndim() != 1 ||
        output.ndim() != input.ndim() || input.size(input.ndim() - 1) != weight.size(0) ||
        (weight.size(0) != 128 && weight.size(0) != 6144) || input.numel() < 1 ||
        input.numel() / weight.size(0) > std::numeric_limits<int>::max())
        TVM_FFI_THROW(ValueError) << "minimax_m3 normalization tensor shape mismatch";
    for (int dimension = 0; dimension < input.ndim(); ++dimension)
        if (input.size(dimension) != output.size(dimension))
            TVM_FFI_THROW(ValueError) << "minimax_m3 normalization output shape mismatch";
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, input.device().device_id));
    const auto* source = reinterpret_cast<const float*>(static_cast<const char*>(input.data_ptr()) +
                                                        input.byte_offset());
    const auto* scale = reinterpret_cast<const float*>(static_cast<const char*>(weight.data_ptr()) +
                                                       weight.byte_offset());
    auto* destination =
        reinterpret_cast<float*>(static_cast<char*>(output.data_ptr()) + output.byte_offset());
    gemma_norm<<<static_cast<unsigned>(input.numel() / weight.size(0)), 256, 0, stream>>>(
        source, scale, destination, static_cast<int>(weight.size(0)));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 normalization launch failed: " << cudaGetErrorString(error);
}

__global__ void merge_experts(const float* residual, const float* shared, const float* values,
                              const float* weights, float* output, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const auto row = index / 6144;
    const auto column = index % 6144;
    double sum = 0.0;
    for (int slot = 0; slot < 4; ++slot)
        sum =
            __dadd_rn(sum, __dmul_rn(static_cast<double>(values[(row * 4 + slot) * 6144 + column]),
                                     static_cast<double>(weights[row * 4 + slot])));
    const float routed = __bfloat162float(__float2bfloat16_rn(__double2float_rn(sum)));
    const float mixture = __bfloat162float(__float2bfloat16_rn(__fadd_rn(shared[index], routed)));
    output[index] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(residual[index], mixture)));
}

void merge(tvm::ffi::TensorView residual, tvm::ffi::TensorView shared, tvm::ffi::TensorView values,
           tvm::ffi::TensorView weights, tvm::ffi::TensorView output) {
    for (const auto& tensor : {residual, shared, values, weights, output}) {
        const auto dtype = tensor.dtype();
        if (!tensor.IsContiguous() || tensor.device().device_type != kDLCUDA ||
            tensor.device().device_id != residual.device().device_id || dtype.code != kDLFloat ||
            dtype.bits != 32 || dtype.lanes != 1)
            TVM_FFI_THROW(ValueError)
                << "minimax_m3 expert merge requires contiguous CUDA FP32 tensors";
    }
    if (residual.ndim() != 2 || shared.ndim() != 2 || values.ndim() != 3 || weights.ndim() != 2 ||
        output.ndim() != 2 || residual.size(0) < 1 || residual.size(0) > 128 ||
        residual.size(1) != 6144 || shared.size(0) != residual.size(0) || shared.size(1) != 6144 ||
        output.size(0) != residual.size(0) || output.size(1) != 6144 ||
        values.size(0) != residual.size(0) || values.size(1) != 4 || values.size(2) != 6144 ||
        weights.size(0) != residual.size(0) || weights.size(1) != 4)
        TVM_FFI_THROW(ValueError) << "minimax_m3 expert merge tensor shape mismatch";
    const auto pointer = [](tvm::ffi::TensorView tensor) {
        return reinterpret_cast<float*>(static_cast<char*>(tensor.data_ptr()) +
                                        tensor.byte_offset());
    };
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, residual.device().device_id));
    const auto count = static_cast<std::size_t>(residual.numel());
    merge_experts<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        pointer(residual), pointer(shared), pointer(values), pointer(weights), pointer(output),
        count);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 expert merge launch failed: " << cudaGetErrorString(error);
}
// Re-evaluate the small router in FP64. Its FP32 GEMM tensor supplies the
// output shape; the independently reduced logits define the numeric result.
__global__ void router_scores(const float* hidden, const float* weight, float* output) {
    __shared__ double sums[256];
    const int row = blockIdx.x;
    const int expert = blockIdx.y;
    double sum = 0.0;
    for (int column = threadIdx.x; column < 6144; column += blockDim.x)
        sum = __dadd_rn(sum, __dmul_rn(static_cast<double>(hidden[row * 6144 + column]),
                                       static_cast<double>(weight[expert * 6144 + column])));
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            sums[threadIdx.x] = __dadd_rn(sums[threadIdx.x], sums[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double logit = __double2float_rn(sums[0]);
        output[row * 128 + expert] = __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-logit))));
    }
}

__global__ void router_weights(const float* selected, float* output, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    double total = 0.0;
    for (int slot = 0; slot < 4; ++slot)
        total = __dadd_rn(total, static_cast<double>(selected[row * 4 + slot]));
    if (total == 0.0) {
        // The Task rejects nonfinite weights before dispatching routed experts.
        for (int slot = 0; slot < 4; ++slot)
            output[row * 4 + slot] = nanf("");
        return;
    }
    for (int slot = 0; slot < 4; ++slot)
        output[row * 4 + slot] = __double2float_rn(
            __ddiv_rn(__dmul_rn(2.0, static_cast<double>(selected[row * 4 + slot])), total));
}

void check_float(tvm::ffi::TensorView tensor, int device) {
    const auto dtype = tensor.dtype();
    if (!tensor.IsContiguous() || tensor.device().device_type != kDLCUDA ||
        tensor.device().device_id != device || dtype.code != kDLFloat || dtype.bits != 32 ||
        dtype.lanes != 1)
        TVM_FFI_THROW(ValueError) << "minimax_m3 routing requires contiguous CUDA FP32 tensors";
}
float* data(tvm::ffi::TensorView tensor) {
    return reinterpret_cast<float*>(static_cast<char*>(tensor.data_ptr()) + tensor.byte_offset());
}
void scores(tvm::ffi::TensorView logits, tvm::ffi::TensorView hidden, tvm::ffi::TensorView weight,
            tvm::ffi::TensorView output) {
    for (const auto& tensor : {logits, hidden, weight, output})
        check_float(tensor, hidden.device().device_id);
    if (hidden.ndim() != 2 || hidden.size(0) < 1 || hidden.size(0) > 128 ||
        hidden.size(1) != 6144 || weight.ndim() != 2 || weight.size(0) != 128 ||
        weight.size(1) != 6144 || logits.ndim() != 2 || logits.size(0) != hidden.size(0) ||
        logits.size(1) != 128 || output.ndim() != 2 || output.size(0) != hidden.size(0) ||
        output.size(1) != 128)
        TVM_FFI_THROW(ValueError) << "minimax_m3 routing scores shape mismatch";
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, hidden.device().device_id));
    router_scores<<<dim3(static_cast<unsigned>(hidden.size(0)), 128), 256, 0, stream>>>(
        data(hidden), data(weight), data(output));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 routing scores launch failed: " << cudaGetErrorString(error);
}
void routing_weights(tvm::ffi::TensorView selected, tvm::ffi::TensorView output) {
    for (const auto& tensor : {selected, output})
        check_float(tensor, selected.device().device_id);
    if (selected.ndim() != 2 || selected.size(0) < 1 || selected.size(0) > 128 ||
        selected.size(1) != 4 || output.ndim() != 2 || output.size(0) != selected.size(0) ||
        output.size(1) != 4)
        TVM_FFI_THROW(ValueError) << "minimax_m3 routing weights shape mismatch";
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, selected.device().device_id));
    router_weights<<<1, 128, 0, stream>>>(data(selected), data(output),
                                          static_cast<int>(selected.size(0)));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 routing weights launch failed: " << cudaGetErrorString(error);
}
// One bounded causal head per block. Preserve FP32 score/probability
// boundaries while evaluating each reduction before its rounding boundary.
__global__ void causal_attention(const float* query, const float* key, const float* value,
                                 float* output) {
    __shared__ float probabilities[128];
    __shared__ double exponentials[128];
    __shared__ float scores[128];
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int column = threadIdx.x;
    if (column <= row) {
        double dot = 0.0;
        for (int d = 0; d < 128; ++d)
            dot = __dadd_rn(
                dot, __dmul_rn(static_cast<double>(query[(row * 64 + head) * 128 + d]),
                               static_cast<double>(key[(column * 4 + head / 16) * 128 + d])));
        scores[column] = __fmul_rn(__double2float_rn(dot), 0.08838834764831845f);
    }
    __syncthreads();
    if (column == 0) {
        float maximum = scores[0];
        for (int position = 1; position <= row; ++position)
            maximum = fmaxf(maximum, scores[position]);
        double total = 0.0;
        for (int position = 0; position <= row; ++position) {
            exponentials[position] = exp(static_cast<double>(scores[position]) - maximum);
            total = __dadd_rn(total, exponentials[position]);
        }
        for (int position = 0; position <= row; ++position)
            probabilities[position] = __double2float_rn(__ddiv_rn(exponentials[position], total));
    }
    __syncthreads();
    double sum = 0.0;
    for (int position = 0; position <= row; ++position)
        sum = __dadd_rn(
            sum, __dmul_rn(static_cast<double>(probabilities[position]),
                           static_cast<double>(value[(position * 4 + head / 16) * 128 + column])));
    output[(row * 64 + head) * 128 + column] =
        __bfloat162float(__float2bfloat16_rn(__double2float_rn(sum)));
}
void attention(tvm::ffi::TensorView query, tvm::ffi::TensorView key, tvm::ffi::TensorView value,
               tvm::ffi::TensorView output) {
    for (const auto& tensor : {query, key, value, output})
        check_float(tensor, query.device().device_id);
    const auto valid = [](tvm::ffi::TensorView tensor, int rows, int heads) {
        return tensor.ndim() == 3 && tensor.size(0) == rows && tensor.size(1) == heads &&
               tensor.size(2) == 128;
    };
    if (query.ndim() != 3 || query.size(0) < 1 || query.size(0) > 128 ||
        !valid(query, static_cast<int>(query.size(0)), 64) ||
        !valid(key, static_cast<int>(query.size(0)), 4) ||
        !valid(value, static_cast<int>(query.size(0)), 4) ||
        !valid(output, static_cast<int>(query.size(0)), 64))
        TVM_FFI_THROW(ValueError) << "minimax_m3 causal attention shape mismatch";
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, query.device().device_id));
    causal_attention<<<dim3(static_cast<unsigned>(query.size(0)), 64), 128, 0, stream>>>(
        data(query), data(key), data(value), data(output));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 causal attention launch failed: " << cudaGetErrorString(error);
}
// Pinned sgl-deep-gemm 0.2.7 NVFP4 pre-dispatch: per-token outer
// multiplier, FP8 per-16 scale, then FP4 codes. The outer multiplier remains
// factored until the first projection's FP32 epilogue.
__global__ void nv_input_quantize(const float* input, float* encoded, float* outer, int width) {
    __shared__ float maxima[256];
    const int row = blockIdx.x;
    float maximum = 0.0f;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
        maximum = fmaxf(maximum, fabsf(input[row * width + column]));
    maxima[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride)
            maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        __syncthreads();
    }
    const float multiplier = __fdiv_rn(fmaxf(maxima[0], 1e-4f), 2688.0f);
    const double midpoints[] = {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0};
    const float levels[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        const float value = input[row * width + column];
        float group_maximum = fabsf(value);
        for (int stride = 8; stride; stride /= 2)
            group_maximum =
                fmaxf(group_maximum, __shfl_xor_sync(0xffffffffu, group_maximum, stride, 16));
        const float raw_scale = __fdiv_rn(group_maximum, __fmul_rn(6.0f, multiplier));
        const auto sf_byte = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
        const auto sf_half = __nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3);
        const float scale = __half2float(__half{sf_half});
        // Compare exact dyadic boundaries in FP64, avoiding reciprocal noise
        // crossing a FP4 tie. No rounding to BF16 occurs before this quantizer.
        const double quantum =
            __dmul_rn(static_cast<double>(scale), static_cast<double>(multiplier));
        float code = 0.0f;
        for (int i = 0; i < 7; ++i) {
            const double boundary = __dmul_rn(quantum, midpoints[i]);
            if (fabs(static_cast<double>(value)) > boundary ||
                (i % 2 && fabs(static_cast<double>(value)) == boundary))
                code = levels[i + 1];
        }
        encoded[row * width + column] = copysignf(__fmul_rn(code, scale), value);
        outer[row * width + column] = multiplier;
    }
}
void nv_input(tvm::ffi::TensorView input, tvm::ffi::TensorView encoded,
              tvm::ffi::TensorView outer) {
    for (const auto& tensor : {input, encoded, outer})
        check_float(tensor, input.device().device_id);
    if (input.ndim() != 2 || input.size(0) < 1 || input.size(0) > 128 || input.size(1) != 6144 ||
        encoded.ndim() != 2 || outer.ndim() != 2 || encoded.size(0) != input.size(0) ||
        outer.size(0) != input.size(0) || encoded.size(1) != 6144 || outer.size(1) != 6144)
        TVM_FFI_THROW(ValueError) << "minimax_m3 NVFP4 input quantization shape mismatch";
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, input.device().device_id));
    nv_input_quantize<<<static_cast<unsigned>(input.size(0)), 256, 0, stream>>>(
        data(input), data(encoded), data(outer), 6144);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 NVFP4 input quantization launch failed: " << cudaGetErrorString(error);
}
__global__ void rotary_position(const float* input, const float* cosine, const float* sine,
                                float* output, int heads, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const int column = index % 128;
    const std::size_t row = index / (heads * 128);
    const std::size_t base = index - column;
    if (column >= 64) {
        output[index] = input[index];
        return;
    }
    const int frequency = column % 32;
    const double left = input[base + frequency];
    const double right = input[base + frequency + 32];
    const double c = cosine[row * 32 + frequency];
    const double s = sine[row * 32 + frequency];
    const double rotated = column < 32 ? __dsub_rn(__dmul_rn(left, c), __dmul_rn(right, s))
                                       : __dadd_rn(__dmul_rn(right, c), __dmul_rn(left, s));
    output[index] = __bfloat162float(__float2bfloat16_rn(__double2float_rn(rotated)));
}
void rope(tvm::ffi::TensorView input, tvm::ffi::TensorView cosine, tvm::ffi::TensorView sine,
          tvm::ffi::TensorView output) {
    for (const auto& tensor : {input, cosine, sine, output})
        check_float(tensor, input.device().device_id);
    if (input.ndim() != 3 || input.size(0) < 1 || input.size(0) > 128 ||
        (input.size(1) != 4 && input.size(1) != 64) || input.size(2) != 128 || output.ndim() != 3 ||
        output.size(0) != input.size(0) || output.size(1) != input.size(1) ||
        output.size(2) != 128 || cosine.ndim() != 2 || sine.ndim() != 2 ||
        cosine.size(0) < input.size(0) || cosine.size(0) > 128 || sine.size(0) != cosine.size(0) ||
        cosine.size(1) != 32 || sine.size(1) != 32)
        TVM_FFI_THROW(ValueError) << "minimax_m3 rotary position shape mismatch";
    const auto stream =
        reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, input.device().device_id));
    const auto count = static_cast<std::size_t>(input.numel());
    rotary_position<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        data(input), data(cosine), data(sine), data(output), static_cast<int>(input.size(1)),
        count);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        TVM_FFI_THROW(RuntimeError)
            << "minimax_m3 rotary position launch failed: " << cudaGetErrorString(error);
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(merge, merge);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(scores, scores);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(routing_weights, routing_weights);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(attention, attention);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(nv_input, nv_input);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(rope, rope);
