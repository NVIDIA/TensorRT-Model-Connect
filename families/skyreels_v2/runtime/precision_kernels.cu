/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/precision_kernels.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>

namespace trtmc::skyreels_v2 {
namespace {

constexpr int kColumns = 512;
constexpr unsigned kWarpMask = 0xffffffff;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;

__global__ void softmax(const float* input, __nv_bfloat16* result, int rows) {
    const int lane = threadIdx.x % kWarpSize;
    const int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize;
    if (row >= rows)
        return;
    input += static_cast<int64_t>(row) * kColumns + lane;
    result += static_cast<int64_t>(row) * kColumns + lane;
    float scores[kColumns / kWarpSize];
    float maximum = -CUDART_INF_F;
    for (int strip = 0; strip < kColumns / kWarpSize; ++strip) {
        scores[strip] = input[strip * kWarpSize];
        maximum = fmaxf(maximum, scores[strip]);
    }
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(kWarpMask, maximum, distance));

    float total = 0;
    for (float& score : scores) {
        score = expf(score - maximum);
        total += score;
    }
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2)
        total += __shfl_xor_sync(kWarpMask, total, distance);

    for (int strip = 0; strip < kColumns / kWarpSize; ++strip)
        result[strip * kWarpSize] = __float2bfloat16_rn(scores[strip] / total);
}

__global__ void rotary(const __nv_bfloat16* source, const float* cosine, const float* sine,
                       __nv_bfloat16* result, int64_t count, int64_t positions, int64_t pairs) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int64_t coordinate = i % (positions * pairs);
    const float left = __bfloat162float(source[2 * i]);
    const float right = __bfloat162float(source[2 * i + 1]);
    const float c = cosine[coordinate];
    const float s = sine[coordinate];
    const float real = __fsub_rn(__fmul_rn(left, c), __fmul_rn(right, s));
    const float imaginary = __fadd_rn(__fmul_rn(left, s), __fmul_rn(right, c));
    result[2 * i] = __float2bfloat16_rn(real);
    result[2 * i + 1] = __float2bfloat16_rn(imaginary);
}
__global__ void patch_bias(const __nv_bfloat16* convolution, const __nv_bfloat16* bias,
                           __nv_bfloat16* output, int64_t count, int64_t width) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float value = __bfloat162float(convolution[i]);
        const float shift = __bfloat162float(bias[i % width]);
        output[i] = __float2bfloat16_rn(value + shift);
    }
}

} // namespace

int launch_softmax(const void* logits, void* probabilities, int rows,
                   cudaStream_t stream) noexcept {
    if (rows <= 0)
        return -1;
    const int blocks = (rows - 1) / kWarpsPerBlock + 1;
    softmax<<<blocks, kWarpSize * kWarpsPerBlock, 0, stream>>>(
        static_cast<const float*>(logits), static_cast<__nv_bfloat16*>(probabilities), rows);
    return static_cast<int>(cudaGetLastError());
}
int launch_rotation(const void* source, const void* cosine, const void* sine, void* result,
                    int64_t heads, int64_t tokens, int64_t width, cudaStream_t stream) noexcept {
    constexpr int block = 256;
    constexpr int64_t max_pairs = static_cast<int64_t>(std::numeric_limits<int>::max()) * block;
    const int64_t pairs = width / 2;
    if (heads <= 0 || tokens <= 0 || pairs <= 0 || heads > max_pairs / tokens / pairs)
        return -1;
    const int64_t count = heads * tokens * pairs;
    const auto blocks = static_cast<unsigned>((count - 1) / block + 1);
    rotary<<<blocks, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(source), static_cast<const float*>(cosine),
        static_cast<const float*>(sine), static_cast<__nv_bfloat16*>(result), count, tokens, pairs);
    return static_cast<int>(cudaGetLastError());
}

int launch_patch_bias(const void* convolution, const void* bias, void* output, int64_t count,
                      int64_t width, cudaStream_t stream) noexcept {
    constexpr int block = 256;
    constexpr int64_t max_count = static_cast<int64_t>(std::numeric_limits<int>::max()) * block;
    if (count <= 0 || count > max_count || width <= 0)
        return -1;
    const auto blocks = static_cast<unsigned>((count - 1) / block + 1);
    patch_bias<<<blocks, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(convolution),
                                             static_cast<const __nv_bfloat16*>(bias),
                                             static_cast<__nv_bfloat16*>(output), count, width);
    return static_cast<int>(cudaGetLastError());
}

} // namespace trtmc::skyreels_v2
