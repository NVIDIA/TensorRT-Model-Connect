/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_5_moe/runtime/gdn_kernels.h"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>

namespace trtmc::qwen3_5_moe {

namespace {

constexpr int kChunk = 32;
constexpr int kDecodeThreads = 128;
constexpr int kDecodeFastThreads = 512;
constexpr int kDecodeKPerThread = 32;
constexpr int kPrepThreads = 128;
constexpr int kIntraThreads = 256;
constexpr int kInterThreads = 256;
constexpr int kNormThreads = 128;
constexpr int kConvRowsPerBlock = 16;
constexpr std::size_t kAlignBytes = 256U;

__host__ __device__ inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1U) / alignment * alignment;
}

template <typename T>
__device__ inline float to_float(T value);

template <>
__device__ inline float to_float<float>(float value) {
    return value;
}

template <>
__device__ inline float to_float<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ inline T from_float(float value);

template <>
__device__ inline float from_float<float>(float value) {
    return value;
}

template <>
__device__ inline __half from_float<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

__device__ inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(x);
    return z / (1.0f + z);
}

__device__ inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ inline float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ inline float block_reduce_sum(float value, float* warp_scratch) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;

    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffffU, value, offset);

    if (lane == 0)
        warp_scratch[warp] = value;
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        total = (lane < num_warps) ? warp_scratch[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            total += __shfl_down_sync(0xffffffffU, total, offset);
        if (lane == 0)
            warp_scratch[0] = total;
    }
    __syncthreads();
    const float result = warp_scratch[0];
    __syncthreads();
    return result;
}

// ============================================================================
// Single-token (T == 1) fast path: zero padding, 2 fused kernel launches.
// ============================================================================

template <typename ActT>
__global__ void
gdn_conv_step_kernel(const ActT* __restrict__ qkv, const ActT* __restrict__ conv_state_in,
                     const ActT* __restrict__ conv_w, const ActT* __restrict__ conv_bias,
                     ActT* __restrict__ present_conv, float* __restrict__ qkv_act, int32_t conv_dim,
                     int32_t d_conv) {
    const int32_t ch = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= conv_dim)
        return;

    const std::size_t row = static_cast<std::size_t>(ch) * static_cast<std::size_t>(d_conv);
    float acc = to_float(conv_bias[ch]);
    for (int32_t j = 0; j < d_conv - 1; ++j) {
        const ActT v = conv_state_in[row + static_cast<std::size_t>(j + 1)];
        present_conv[row + static_cast<std::size_t>(j)] = v;
        acc += to_float(v) * to_float(conv_w[row + static_cast<std::size_t>(j)]);
    }
    const ActT newest = qkv[ch];
    present_conv[row + static_cast<std::size_t>(d_conv - 1)] = newest;
    acc += to_float(newest) * to_float(conv_w[row + static_cast<std::size_t>(d_conv - 1)]);
    const float conv_out = to_float(from_float<ActT>(acc));
    qkv_act[ch] = to_float(from_float<ActT>(silu_f(conv_out)));
}

template <typename ActT>
__global__ void
gdn_decode_step_kernel(const float* __restrict__ qkv_act, const ActT* __restrict__ z,
                       const ActT* __restrict__ a_raw, const ActT* __restrict__ b_raw,
                       const float* __restrict__ A, const float* __restrict__ dt_bias,
                       const float* __restrict__ norm_w, const float* __restrict__ ssm_state_in,
                       ActT* __restrict__ out, float* __restrict__ present_ssm, int32_t num_heads,
                       int32_t num_kv_heads, int32_t head_dim, int32_t gate_type, float eps) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= num_heads)
        return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t heads_per_group = num_heads / num_kv_heads;
    const int32_t kv_h = h / heads_per_group;
    const int32_t qk_dim = num_kv_heads * head_dim;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + head_dim;
    float* s_delta = s_k + head_dim;
    float* s_out = s_delta + head_dim;
    float* s_warp = s_out + head_dim;

    const float* q_src =
        qkv_act + static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    const float* k_src = qkv_act + static_cast<std::size_t>(qk_dim) +
                         static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    const float* v_src = qkv_act + static_cast<std::size_t>(2 * qk_dim) +
                         static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int32_t d = tid; d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
        const float qv = q_src[d];
        const float kv = k_src[d];
        s_q[d] = qv;
        s_k[d] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    const float q_inv = rsqrtf(block_reduce_sum(q_sq, s_warp) + eps);
    const float q_scale = rsqrtf(static_cast<float>(head_dim));
    const float k_inv = rsqrtf(block_reduce_sum(k_sq, s_warp) + eps);
    for (int32_t d = tid; d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
        s_q[d] = to_float(from_float<ActT>(s_q[d] * q_inv)) * q_scale;
        s_k[d] = to_float(from_float<ActT>(s_k[d] * k_inv));
    }
    __syncthreads();

    const float g_val = A[h] * softplus_f(to_float(a_raw[h]) + dt_bias[h]);
    const float decay_exp = expf(g_val);
    const float beta = to_float(from_float<ActT>(sigmoid_f(to_float(b_raw[h]))));

    const std::size_t state_offset = static_cast<std::size_t>(h) *
                                     static_cast<std::size_t>(head_dim) *
                                     static_cast<std::size_t>(head_dim);
    const float* s_in = ssm_state_in + state_offset;
    float* s_dst = present_ssm + state_offset;

    for (int32_t v = tid; v < head_dim; v += static_cast<int32_t>(blockDim.x)) {
        float kv_mem = 0.0f;
        for (int32_t k = 0; k < head_dim; ++k) {
            kv_mem += (decay_exp * s_in[static_cast<std::size_t>(k) * head_dim + v]) * s_k[k];
        }
        s_delta[v] = (v_src[v] - kv_mem) * beta;
    }

    float out_sq = 0.0f;
    for (int32_t v = tid; v < head_dim; v += static_cast<int32_t>(blockDim.x)) {
        const float delta_v = s_delta[v];
        float out_v = 0.0f;
        for (int32_t k = 0; k < head_dim; ++k) {
            const std::size_t idx = static_cast<std::size_t>(k) * head_dim + v;
            const float s_new = decay_exp * s_in[idx] + s_k[k] * delta_v;
            s_dst[idx] = s_new;
            out_v += s_new * s_q[k];
        }
        const float out_act = to_float(from_float<ActT>(out_v));
        s_out[v] = out_act;
        out_sq += out_act * out_act;
    }

    const float inv_rms =
        rsqrtf(block_reduce_sum(out_sq, s_warp) / static_cast<float>(head_dim) + eps);
    const std::size_t head_base = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    for (int32_t v = tid; v < head_dim; v += static_cast<int32_t>(blockDim.x)) {
        const float normed = s_out[v] * inv_rms * norm_w[head_base + v];
        const float zv = to_float(z[head_base + v]);
        const float gate =
            (gate_type == static_cast<int32_t>(GdnGateType::kSigmoid)) ? sigmoid_f(zv) : silu_f(zv);
        out[head_base + v] = from_float<ActT>(normed * gate);
    }
}

template <typename ActT>
__global__ void gdn_decode_step_fast_kernel(
    const float* __restrict__ qkv_act, const ActT* __restrict__ z, const ActT* __restrict__ a_raw,
    const ActT* __restrict__ b_raw, const float* __restrict__ A, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w, const float* __restrict__ ssm_state_in,
    ActT* __restrict__ out, float* __restrict__ present_ssm, int32_t num_heads,
    int32_t num_kv_heads, int32_t head_dim, int32_t gate_type, float eps) {
    // Fast single-pass T=1 kernel for head_dim <= 128: 4 k-groups x 128 v-threads.
    // Reads ssm_state_in once into registers, updates in place, and writes present_ssm once.
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= num_heads)
        return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t v = tid & 127;
    const int32_t grp = tid >> 7; // 0..3
    const int32_t heads_per_group = num_heads / num_kv_heads;
    const int32_t kv_h = h / heads_per_group;
    const int32_t qk_dim = num_kv_heads * head_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_part[4][128];
    __shared__ float s_out[128];
    __shared__ float s_warp[32];

    const float* q_src =
        qkv_act + static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    const float* k_src = qkv_act + static_cast<std::size_t>(qk_dim) +
                         static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    const float* v_src = qkv_act + static_cast<std::size_t>(2 * qk_dim) +
                         static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    if (tid < head_dim) {
        const float qv = q_src[tid];
        const float kv = k_src[tid];
        s_q[tid] = qv;
        s_k[tid] = kv;
        q_sq = qv * qv;
        k_sq = kv * kv;
    }
    const float q_inv = rsqrtf(block_reduce_sum(q_sq, s_warp) + eps);
    const float q_scale = rsqrtf(static_cast<float>(head_dim));
    const float k_inv = rsqrtf(block_reduce_sum(k_sq, s_warp) + eps);
    if (tid < head_dim) {
        s_q[tid] = to_float(from_float<ActT>(s_q[tid] * q_inv)) * q_scale;
        s_k[tid] = to_float(from_float<ActT>(s_k[tid] * k_inv));
    }
    __syncthreads();

    const float g_val = A[h] * softplus_f(to_float(a_raw[h]) + dt_bias[h]);
    const float decay_exp = expf(g_val);
    const float beta = to_float(from_float<ActT>(sigmoid_f(to_float(b_raw[h]))));

    const std::size_t state_offset = static_cast<std::size_t>(h) *
                                     static_cast<std::size_t>(head_dim) *
                                     static_cast<std::size_t>(head_dim);
    const float* s_in = ssm_state_in + state_offset;
    float* s_dst = present_ssm + state_offset;

    const int32_t k_base = grp * kDecodeKPerThread;
    float s_reg[kDecodeKPerThread];
    float kv_part = 0.0f;
    if (v < head_dim) {
#pragma unroll
        for (int32_t r = 0; r < kDecodeKPerThread; ++r) {
            const int32_t k = k_base + r;
            if (k < head_dim) {
                const float decayed = decay_exp * s_in[static_cast<std::size_t>(k) * head_dim + v];
                s_reg[r] = decayed;
                kv_part += decayed * s_k[k];
            }
        }
        s_part[grp][v] = kv_part;
    }
    __syncthreads();

    if (grp == 0 && v < head_dim) {
        const float kv_mem = s_part[0][v] + s_part[1][v] + s_part[2][v] + s_part[3][v];
        s_delta[v] = (v_src[v] - kv_mem) * beta;
    }
    __syncthreads();

    float out_part = 0.0f;
    if (v < head_dim) {
        const float delta_v = s_delta[v];
#pragma unroll
        for (int32_t r = 0; r < kDecodeKPerThread; ++r) {
            const int32_t k = k_base + r;
            if (k < head_dim) {
                const float s_new = s_reg[r] + s_k[k] * delta_v;
                s_dst[static_cast<std::size_t>(k) * head_dim + v] = s_new;
                out_part += s_new * s_q[k];
            }
        }
        s_part[grp][v] = out_part;
    }
    __syncthreads();

    float out_sq = 0.0f;
    if (grp == 0 && v < head_dim) {
        const float ov =
            to_float(from_float<ActT>(s_part[0][v] + s_part[1][v] + s_part[2][v] + s_part[3][v]));
        s_out[v] = ov;
        out_sq = ov * ov;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(out_sq, s_warp) / static_cast<float>(head_dim) + eps);
    if (grp == 0 && v < head_dim) {
        const std::size_t head_base =
            static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
        const float normed = s_out[v] * inv_rms * norm_w[head_base + v];
        const float zv = to_float(z[head_base + v]);
        const float gate =
            (gate_type == static_cast<int32_t>(GdnGateType::kSigmoid)) ? sigmoid_f(zv) : silu_f(zv);
        out[head_base + v] = from_float<ActT>(normed * gate);
    }
}

// ============================================================================
// Multi-token (T > 1) dynamic chunked WY prefill path.
// ============================================================================

template <typename ActT>
__global__ void
gdn_conv_prefill_kernel(const ActT* __restrict__ qkv, const ActT* __restrict__ conv_state_in,
                        const ActT* __restrict__ conv_w, const ActT* __restrict__ conv_bias,
                        ActT* __restrict__ present_conv, float* __restrict__ qkv_act,
                        int32_t seq_len, int32_t conv_dim, int32_t d_conv) {
    const int32_t ch = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= conv_dim)
        return;

    const std::size_t w_row = static_cast<std::size_t>(ch) * static_cast<std::size_t>(d_conv);
    const float bias = to_float(conv_bias[ch]);

    if (blockIdx.y == 0) {
        const int32_t keep = d_conv - seq_len;
        for (int32_t j = 0; j < d_conv; ++j) {
            ActT val;
            if (j < keep) {
                val = conv_state_in[w_row + static_cast<std::size_t>(j + seq_len)];
            } else {
                const int32_t t_src = seq_len - d_conv + j;
                val = qkv[static_cast<std::size_t>(t_src) * conv_dim + ch];
            }
            present_conv[w_row + static_cast<std::size_t>(j)] = val;
        }
    }

    const int32_t t_start = static_cast<int32_t>(blockIdx.y) * kConvRowsPerBlock;
    const int32_t t_end =
        (t_start + kConvRowsPerBlock < seq_len) ? (t_start + kConvRowsPerBlock) : seq_len;
    float w_reg[8];
    const bool cached_w = (d_conv <= 8);
    if (cached_w) {
        for (int32_t j = 0; j < d_conv; ++j)
            w_reg[j] = to_float(conv_w[w_row + static_cast<std::size_t>(j)]);
    }

    for (int32_t t = t_start; t < t_end; ++t) {
        float acc = bias;
        for (int32_t j = 0; j < d_conv; ++j) {
            const int32_t hist_idx = t + j + 1;
            const ActT sample =
                (hist_idx < d_conv)
                    ? conv_state_in[w_row + static_cast<std::size_t>(hist_idx)]
                    : qkv[static_cast<std::size_t>(hist_idx - d_conv) * conv_dim + ch];
            const float wj =
                cached_w ? w_reg[j] : to_float(conv_w[w_row + static_cast<std::size_t>(j)]);
            acc += to_float(sample) * wj;
        }
        const float conv_out = to_float(from_float<ActT>(acc));
        qkv_act[static_cast<std::size_t>(t) * conv_dim + ch] =
            to_float(from_float<ActT>(silu_f(conv_out)));
    }
}

template <typename ActT>
__global__ void gdn_prep_chunk_kernel(const float* __restrict__ qkv_act,
                                      const ActT* __restrict__ a_raw,
                                      const ActT* __restrict__ b_raw, const float* __restrict__ A,
                                      const float* __restrict__ dt_bias, float* __restrict__ ws_q,
                                      float* __restrict__ ws_k, float* __restrict__ ws_u,
                                      float* __restrict__ ws_gcum, float* __restrict__ ws_beta,
                                      int32_t seq_len, int32_t conv_dim, int32_t num_heads,
                                      int32_t num_kv_heads, int32_t head_dim, float eps) {
    // Grid: (num_chunks, num_heads); Block: 128 threads (4 warps).
    // Each warp normalizes one token at a time with warp-shuffle reductions (zero inner barriers).
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t t0 = c * kChunk;
    const int32_t len = (t0 + kChunk <= seq_len) ? kChunk : (seq_len - t0);
    if (len <= 0)
        return;

    const int32_t heads_per_group = num_heads / num_kv_heads;
    const int32_t kv_h = h / heads_per_group;
    const int32_t qk_dim = num_kv_heads * head_dim;
    const float q_scale = rsqrtf(static_cast<float>(head_dim));

    if (tid < len) {
        const int32_t t = t0 + tid;
        const std::size_t row = static_cast<std::size_t>(t) * num_heads + h;
        ws_gcum[static_cast<std::size_t>(h) * seq_len + t] =
            A[h] * softplus_f(to_float(a_raw[row]) + dt_bias[h]);
        ws_beta[static_cast<std::size_t>(h) * seq_len + t] =
            to_float(from_float<ActT>(sigmoid_f(to_float(b_raw[row]))));
    }

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t num_warps = static_cast<int32_t>(blockDim.x) >> 5;

    for (int32_t i = warp; i < len; i += num_warps) {
        const int32_t t = t0 + i;
        const float* row_in = qkv_act + static_cast<std::size_t>(t) * conv_dim;
        const float* q_src = row_in + static_cast<std::size_t>(kv_h) * head_dim;
        const float* k_src =
            row_in + static_cast<std::size_t>(qk_dim) + static_cast<std::size_t>(kv_h) * head_dim;
        const float* v_src =
            row_in + static_cast<std::size_t>(2 * qk_dim) + static_cast<std::size_t>(h) * head_dim;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const float qv = q_src[d];
            const float kv = k_src[d];
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffU, q_sq, offset);
            k_sq += __shfl_xor_sync(0xffffffffU, k_sq, offset);
        }
        const float q_inv = rsqrtf(q_sq + eps);
        const float k_inv = rsqrtf(k_sq + eps);

        const std::size_t dst =
            (static_cast<std::size_t>(h) * seq_len + static_cast<std::size_t>(t)) * head_dim;
        for (int32_t d = lane; d < head_dim; d += 32) {
            ws_q[dst + d] = to_float(from_float<ActT>(q_src[d] * q_inv)) * q_scale;
            ws_k[dst + d] = to_float(from_float<ActT>(k_src[d] * k_inv));
            ws_u[dst + d] = v_src[d];
        }
    }
}

__global__ void gdn_intra_chunk_kernel(const float* __restrict__ ws_q,
                                       const float* __restrict__ ws_k,
                                       const float* __restrict__ ws_gcum,
                                       const float* __restrict__ ws_beta, float* __restrict__ ws_w,
                                       float* __restrict__ ws_u, float* __restrict__ ws_qk,
                                       int32_t seq_len, int32_t num_chunks, int32_t head_dim) {
    // Grid: (num_chunks, num_heads); Block: 256 threads.
    // Stages Q and K chunks in shared memory so QK, KK, W, and U compute from SMEM with zero
    // redundant global memory reads.
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t t0 = c * kChunk;
    const int32_t len = (t0 + kChunk <= seq_len) ? kChunk : (seq_len - t0);
    if (len <= 0)
        return;

    const std::size_t seq_off = static_cast<std::size_t>(h) * seq_len + t0;
    const float* q_chunk = ws_q + seq_off * head_dim;
    const float* k_chunk = ws_k + seq_off * head_dim;
    const float* g_chunk = ws_gcum + seq_off;
    const float* b_chunk = ws_beta + seq_off;
    float* w_chunk = ws_w + seq_off * head_dim;
    float* u_chunk = ws_u + seq_off * head_dim;
    float* qk_chunk = ws_qk + (static_cast<std::size_t>(h) * num_chunks + c) * (kChunk * kChunk);

    extern __shared__ float smem[];
    float* s_q = smem;                                              // [kChunk, head_dim]
    float* s_k = s_q + static_cast<std::size_t>(kChunk) * head_dim; // [kChunk, head_dim]
    float* s_a = s_k + static_cast<std::size_t>(kChunk) * head_dim; // [kChunk, kChunk]
    float* s_inv = s_a + kChunk * kChunk;                           // [kChunk, kChunk]
    float* s_g = s_inv + kChunk * kChunk;                           // [kChunk]
    float* s_beta = s_g + kChunk;                                   // [kChunk]

    const int32_t chunk_elems = len * head_dim;
    for (int32_t idx = tid; idx < chunk_elems; idx += static_cast<int32_t>(blockDim.x)) {
        s_q[idx] = q_chunk[idx];
        s_k[idx] = k_chunk[idx];
    }
    if (tid < len) {
        s_g[tid] = g_chunk[tid];
        s_beta[tid] = b_chunk[tid];
    }
    __syncthreads();

    // 1. Build strictly lower-triangular A_strict[i, j] and causal QK_attn[i, j] from SMEM.
    for (int32_t idx = tid; idx < kChunk * kChunk; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t i = idx / kChunk;
        const int32_t j = idx % kChunk;
        float a_val = 0.0f;
        float qk_val = 0.0f;
        if (i < len && j <= i) {
            double log_decay = 0.0;
            for (int32_t m = j + 1; m <= i; ++m)
                log_decay += static_cast<double>(s_g[m]);
            const float decay = static_cast<float>(exp(log_decay));
            const float* q_i = s_q + static_cast<std::size_t>(i) * head_dim;
            const float* k_i = s_k + static_cast<std::size_t>(i) * head_dim;
            const float* k_j = s_k + static_cast<std::size_t>(j) * head_dim;
            float dot_qk = 0.0f;
            float dot_kk = 0.0f;
#pragma unroll 8
            for (int32_t d = 0; d < head_dim; ++d) {
                const float kj = k_j[d];
                dot_qk += q_i[d] * kj;
                if (j < i)
                    dot_kk += k_i[d] * kj;
            }
            qk_val = decay * dot_qk;
            if (j < i)
                a_val = s_beta[i] * decay * dot_kk;
        }
        s_a[idx] = a_val;
        qk_chunk[idx] = qk_val;
        s_inv[idx] = (i == j && i < len) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 2. Exact unit lower-triangular inverse: column j is independent across threads j < len.
    if (tid < len) {
        const int32_t j = tid;
        for (int32_t i = j + 1; i < len; ++i) {
            float sum = -s_a[i * kChunk + j];
            for (int32_t m = j + 1; m < i; ++m)
                sum -= s_a[i * kChunk + m] * s_inv[m * kChunk + j];
            s_inv[i * kChunk + j] = sum;
        }
    }

    double g_prefix = 0.0;
    if (tid < len) {
        for (int32_t m = 0; m <= tid; ++m)
            g_prefix += static_cast<double>(s_g[m]);
    }
    __syncthreads();
    if (tid < len)
        s_g[tid] = static_cast<float>(exp(g_prefix));
    __syncthreads();

    // Reuse s_q for v_scaled and scale s_k in place to k_scaled while column inverse completes.
    // Wait for step 1 reads of s_q/s_k (already complete above) before overwriting.
    for (int32_t idx = tid; idx < chunk_elems; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t j = idx / head_dim;
        const float bj = s_beta[j];
        s_k[idx] = s_k[idx] * (bj * s_g[j]);
        s_q[idx] = u_chunk[idx] * bj;
    }
    __syncthreads();

    // 3. Compute WY matrices W[i, d] and U[i, d] in parallel across all (i, d) from SMEM.
    for (int32_t idx = tid; idx < chunk_elems; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t i = idx / head_dim;
        const int32_t d = idx % head_dim;
        float w_acc = 0.0f;
        float u_acc = 0.0f;
        const float* inv_row = s_inv + i * kChunk;
#pragma unroll 8
        for (int32_t j = 0; j <= i; ++j) {
            const float mij = inv_row[j];
            const std::size_t off = static_cast<std::size_t>(j) * head_dim + d;
            w_acc += mij * s_k[off];
            u_acc += mij * s_q[off];
        }
        w_chunk[idx] = w_acc;
        u_chunk[idx] = u_acc;
    }
}

__global__ void
gdn_inter_chunk_kernel(const float* __restrict__ ws_q, const float* __restrict__ ws_k,
                       const float* __restrict__ ws_w, const float* __restrict__ ws_u,
                       const float* __restrict__ ws_gcum, const float* __restrict__ ws_qk,
                       const float* __restrict__ ssm_state_in, float* __restrict__ out_raw,
                       float* __restrict__ present_ssm, int32_t seq_len, int32_t num_chunks,
                       int32_t num_heads, int32_t head_dim, int32_t v_tile) {
    // Grid: (num_heads, ceil(head_dim / v_tile)); Block: 256 threads.
    // Keeps [head_dim, v_tile] state S in SMEM across all chunks and stages each chunk's
    // W/Q/K [kChunk, head_dim] slice into SMEM once per phase for coalesced, high-throughput FP32
    // GEMM inner loops.
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t v_base = static_cast<int32_t>(blockIdx.y) * v_tile;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t d_inner = num_heads * head_dim;

    extern __shared__ float smem[];
    float* s_state = smem;                                                // [head_dim, v_tile]
    float* s_mat = s_state + static_cast<std::size_t>(head_dim) * v_tile; // [kChunk, head_dim]
    float* s_vnew = s_mat + static_cast<std::size_t>(kChunk) * head_dim;  // [kChunk, v_tile]
    float* s_qk = s_vnew + static_cast<std::size_t>(kChunk) * v_tile;     // [kChunk, kChunk]
    float* s_gcum = s_qk + kChunk * kChunk;                               // [kChunk]
    float* s_kdecay = s_gcum + kChunk;                                    // [kChunk]

    const std::size_t state_head_off = static_cast<std::size_t>(h) * head_dim * head_dim;
    const float* s_in_head = ssm_state_in + state_head_off;
    float* s_out_head = present_ssm + state_head_off;

    const int32_t state_elems = head_dim * v_tile;
    for (int32_t idx = tid; idx < state_elems; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t k = idx / v_tile;
        const int32_t vl = idx % v_tile;
        const int32_t vg = v_base + vl;
        s_state[idx] =
            (vg < head_dim) ? s_in_head[static_cast<std::size_t>(k) * head_dim + vg] : 0.0f;
    }
    __syncthreads();

    for (int32_t c = 0; c < num_chunks; ++c) {
        const int32_t t0 = c * kChunk;
        const int32_t len = (t0 + kChunk <= seq_len) ? kChunk : (seq_len - t0);
        const std::size_t seq_off = static_cast<std::size_t>(h) * seq_len + t0;
        const float* q_chunk = ws_q + seq_off * head_dim;
        const float* k_chunk = ws_k + seq_off * head_dim;
        const float* w_chunk = ws_w + seq_off * head_dim;
        const float* u_chunk = ws_u + seq_off * head_dim;
        const float* g_chunk = ws_gcum + seq_off;
        const float* qk_chunk =
            ws_qk + (static_cast<std::size_t>(h) * num_chunks + c) * (kChunk * kChunk);

        const int32_t mat_elems = len * head_dim;
        if (tid < len)
            s_gcum[tid] = g_chunk[tid];
        for (int32_t idx = tid; idx < len * kChunk; idx += static_cast<int32_t>(blockDim.x))
            s_qk[idx] = qk_chunk[idx];
        for (int32_t idx = tid; idx < mat_elems; idx += static_cast<int32_t>(blockDim.x))
            s_mat[idx] = w_chunk[idx];
        __syncthreads();

        double g_prefix = 0.0;
        double g_suffix = 0.0;
        if (tid < len) {
            for (int32_t m = 0; m <= tid; ++m)
                g_prefix += static_cast<double>(s_gcum[m]);
            for (int32_t m = tid + 1; m < len; ++m)
                g_suffix += static_cast<double>(s_gcum[m]);
        }
        __syncthreads();
        if (tid < len) {
            s_gcum[tid] = static_cast<float>(exp(g_prefix));
            s_kdecay[tid] = static_cast<float>(exp(g_suffix));
        }
        __syncthreads();

        // Step A: v_new = U - W @ S (from SMEM s_mat and s_state).
        const int32_t chunk_v_elems = len * v_tile;
        for (int32_t idx = tid; idx < chunk_v_elems; idx += static_cast<int32_t>(blockDim.x)) {
            const int32_t i = idx / v_tile;
            const int32_t vl = idx % v_tile;
            const int32_t vg = v_base + vl;
            if (vg < head_dim) {
                float acc = u_chunk[static_cast<std::size_t>(i) * head_dim + vg];
                const float* w_row = s_mat + static_cast<std::size_t>(i) * head_dim;
#pragma unroll 8
                for (int32_t k = 0; k < head_dim; ++k)
                    acc -= w_row[k] * s_state[k * v_tile + vl];
                s_vnew[idx] = acc;
            }
        }
        __syncthreads();

        // Stage Q into s_mat for Step B.
        for (int32_t idx = tid; idx < mat_elems; idx += static_cast<int32_t>(blockDim.x))
            s_mat[idx] = q_chunk[idx];
        __syncthreads();

        // Step B: out_raw = exp(g_cum) * (Q @ S) + QK_attn @ v_new.
        for (int32_t idx = tid; idx < chunk_v_elems; idx += static_cast<int32_t>(blockDim.x)) {
            const int32_t i = idx / v_tile;
            const int32_t vl = idx % v_tile;
            const int32_t vg = v_base + vl;
            if (vg < head_dim) {
                float qs = 0.0f;
                const float* q_row = s_mat + static_cast<std::size_t>(i) * head_dim;
#pragma unroll 8
                for (int32_t k = 0; k < head_dim; ++k)
                    qs += q_row[k] * s_state[k * v_tile + vl];
                float intra = 0.0f;
                const float* qk_row = s_qk + i * kChunk;
#pragma unroll 8
                for (int32_t j = 0; j <= i; ++j)
                    intra += qk_row[j] * s_vnew[j * v_tile + vl];
                out_raw[static_cast<std::size_t>(t0 + i) * d_inner +
                        static_cast<std::size_t>(h) * head_dim + vg] = s_gcum[i] * qs + intra;
            }
        }
        __syncthreads();

        // Stage decayed K into s_mat for Step C.
        for (int32_t idx = tid; idx < mat_elems; idx += static_cast<int32_t>(blockDim.x)) {
            const int32_t i = idx / head_dim;
            s_mat[idx] = k_chunk[idx] * s_kdecay[i];
        }
        __syncthreads();

        // Step C: S = exp(g_last) * S + (K_dec)^T @ v_new.
        const float decay_last = s_gcum[len - 1];
        for (int32_t idx = tid; idx < state_elems; idx += static_cast<int32_t>(blockDim.x)) {
            const int32_t k = idx / v_tile;
            const int32_t vl = idx % v_tile;
            if (v_base + vl < head_dim) {
                float s_val = decay_last * s_state[idx];
#pragma unroll 8
                for (int32_t i = 0; i < len; ++i)
                    s_val +=
                        s_mat[static_cast<std::size_t>(i) * head_dim + k] * s_vnew[i * v_tile + vl];
                s_state[idx] = s_val;
            }
        }
        __syncthreads();
    }

    for (int32_t idx = tid; idx < state_elems; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t k = idx / v_tile;
        const int32_t vl = idx % v_tile;
        const int32_t vg = v_base + vl;
        if (vg < head_dim)
            s_out_head[static_cast<std::size_t>(k) * head_dim + vg] = s_state[idx];
    }
}

template <typename ActT>
__global__ void gdn_gated_norm_kernel(const float* __restrict__ out_raw, const ActT* __restrict__ z,
                                      const float* __restrict__ norm_w, ActT* __restrict__ out,
                                      int32_t seq_len, int32_t num_heads, int32_t head_dim,
                                      int32_t gate_type, float eps) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (t >= seq_len || h >= num_heads)
        return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t d_inner = num_heads * head_dim;
    const std::size_t head_off = static_cast<std::size_t>(h) * head_dim;
    const std::size_t base = static_cast<std::size_t>(t) * d_inner + head_off;

    __shared__ float s_warp[32];
    float sq_sum = 0.0f;
    for (int32_t d = tid; d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
        const float v = to_float(from_float<ActT>(out_raw[base + d]));
        sq_sum += v * v;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(sq_sum, s_warp) / static_cast<float>(head_dim) + eps);

    for (int32_t d = tid; d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
        const float v = to_float(from_float<ActT>(out_raw[base + d]));
        const float normed = v * inv_rms * norm_w[head_off + d];
        const float zv = to_float(z[base + d]);
        const float gate =
            (gate_type == static_cast<int32_t>(GdnGateType::kSigmoid)) ? sigmoid_f(zv) : silu_f(zv);
        out[base + d] = from_float<ActT>(normed * gate);
    }
}

struct WorkspaceLayout {
    float* qkv_act; // Also reused as out_raw after Stage 2 (conv_dim >= d_inner).
    float* q;
    float* k;
    float* w;
    float* u;
    float* gcum;
    float* beta;
    float* qk;
    std::size_t total_bytes;
};

bool compute_workspace_layout(std::int64_t seq_len, std::int32_t conv_dim, std::int32_t num_heads,
                              std::int32_t head_dim, void* base, WorkspaceLayout& layout) noexcept {
    if (seq_len <= 0 || conv_dim <= 0 || num_heads <= 0 || head_dim <= 0)
        return false;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    auto checked_mul = [max_size](std::size_t a, std::size_t b, std::size_t& out) -> bool {
        if (a != 0U && b > max_size / a)
            return false;
        out = a * b;
        return true;
    };
    auto checked_add = [max_size](std::size_t a, std::size_t b, std::size_t& out) -> bool {
        if (b > max_size - a)
            return false;
        out = a + b;
        return true;
    };

    const auto t = static_cast<std::size_t>(seq_len);
    const auto cdim = static_cast<std::size_t>(conv_dim);
    const auto heads = static_cast<std::size_t>(num_heads);
    const auto hdim = static_cast<std::size_t>(head_dim);
    const std::size_t num_chunks = (t + static_cast<std::size_t>(kChunk) - 1U) / kChunk;

    std::size_t qkv_elems = 0;
    std::size_t th = 0;
    std::size_t thd = 0;
    std::size_t qk_elems = 0;
    if (!checked_mul(t, cdim, qkv_elems) || !checked_mul(t, heads, th) ||
        !checked_mul(th, hdim, thd) || !checked_mul(num_chunks, heads, qk_elems) ||
        !checked_mul(qk_elems, static_cast<std::size_t>(kChunk * kChunk), qk_elems))
        return false;

    std::size_t qkv_bytes = 0;
    std::size_t thd_bytes = 0;
    std::size_t th_bytes = 0;
    std::size_t qk_bytes = 0;
    if (!checked_mul(qkv_elems, sizeof(float), qkv_bytes) ||
        !checked_mul(thd, sizeof(float), thd_bytes) || !checked_mul(th, sizeof(float), th_bytes) ||
        !checked_mul(qk_elems, sizeof(float), qk_bytes))
        return false;

    auto* ptr = static_cast<std::uint8_t*>(base);
    std::size_t offset = 0;
    auto alloc = [&](std::size_t bytes, float*& dst) -> bool {
        const std::size_t aligned = align_up(bytes, kAlignBytes);
        if (aligned < bytes)
            return false;
        dst = ptr ? reinterpret_cast<float*>(ptr + offset) : nullptr;
        return checked_add(offset, aligned, offset);
    };

    if (!alloc(qkv_bytes, layout.qkv_act) || !alloc(thd_bytes, layout.q) ||
        !alloc(thd_bytes, layout.k) || !alloc(thd_bytes, layout.w) || !alloc(thd_bytes, layout.u) ||
        !alloc(th_bytes, layout.gcum) || !alloc(th_bytes, layout.beta) ||
        !alloc(qk_bytes, layout.qk))
        return false;

    layout.total_bytes = offset;
    return layout.total_bytes <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
}

template <typename ActT>
cudaError_t dispatch_typed(const GdnForwardParams& p, cudaStream_t stream) {
    WorkspaceLayout ws{};
    if (!compute_workspace_layout(p.seq_len, p.conv_dim, p.num_heads, p.head_dim, p.workspace, ws))
        return cudaErrorInvalidValue;
    if (p.workspace_bytes < ws.total_bytes)
        return cudaErrorInvalidValue;

    const auto* qkv = static_cast<const ActT*>(p.qkv);
    const auto* z = static_cast<const ActT*>(p.z);
    const auto* a_raw = static_cast<const ActT*>(p.a_raw);
    const auto* b_raw = static_cast<const ActT*>(p.b_raw);
    const auto* conv_state_in = static_cast<const ActT*>(p.conv_state_in);
    const auto* conv_w = static_cast<const ActT*>(p.conv_w);
    const auto* conv_bias = static_cast<const ActT*>(p.conv_bias);
    auto* out = static_cast<ActT*>(p.out);
    auto* present_conv = static_cast<ActT*>(p.present_conv);
    const int32_t gate_type = static_cast<int32_t>(p.gate_type);

    if (p.seq_len == 1) {
        const int32_t conv_blocks = (p.conv_dim + 255) / 256;
        gdn_conv_step_kernel<ActT><<<conv_blocks, 256, 0, stream>>>(
            qkv, conv_state_in, conv_w, conv_bias, present_conv, ws.qkv_act, p.conv_dim, p.d_conv);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            return err;

        if (p.head_dim <= 128) {
            gdn_decode_step_fast_kernel<ActT><<<p.num_heads, kDecodeFastThreads, 0, stream>>>(
                ws.qkv_act, z, a_raw, b_raw, p.A, p.dt_bias, p.norm_w, p.ssm_state_in, out,
                p.present_ssm, p.num_heads, p.num_kv_heads, p.head_dim, gate_type, p.eps);
            return cudaGetLastError();
        }

        const std::size_t decode_smem =
            (static_cast<std::size_t>(4) * static_cast<std::size_t>(p.head_dim) + 32U) *
            sizeof(float);
        gdn_decode_step_kernel<ActT><<<p.num_heads, kDecodeThreads, decode_smem, stream>>>(
            ws.qkv_act, z, a_raw, b_raw, p.A, p.dt_bias, p.norm_w, p.ssm_state_in, out,
            p.present_ssm, p.num_heads, p.num_kv_heads, p.head_dim, gate_type, p.eps);
        return cudaGetLastError();
    }

    const int32_t num_chunks = (p.seq_len + kChunk - 1) / kChunk;

    const dim3 conv_grid(
        static_cast<unsigned int>((p.conv_dim + 127) / 128),
        static_cast<unsigned int>((p.seq_len + kConvRowsPerBlock - 1) / kConvRowsPerBlock));
    gdn_conv_prefill_kernel<ActT>
        <<<conv_grid, 128, 0, stream>>>(qkv, conv_state_in, conv_w, conv_bias, present_conv,
                                        ws.qkv_act, p.seq_len, p.conv_dim, p.d_conv);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        return err;

    const dim3 chunk_grid(static_cast<unsigned int>(num_chunks),
                          static_cast<unsigned int>(p.num_heads));
    gdn_prep_chunk_kernel<ActT><<<chunk_grid, kPrepThreads, 0, stream>>>(
        ws.qkv_act, a_raw, b_raw, p.A, p.dt_bias, ws.q, ws.k, ws.u, ws.gcum, ws.beta, p.seq_len,
        p.conv_dim, p.num_heads, p.num_kv_heads, p.head_dim, p.eps);
    err = cudaGetLastError();
    if (err != cudaSuccess)
        return err;

    const std::size_t intra_smem =
        (static_cast<std::size_t>(2 * kChunk) * p.head_dim +
         static_cast<std::size_t>(2 * kChunk * kChunk) + static_cast<std::size_t>(2 * kChunk)) *
        sizeof(float);
    if (intra_smem > 48U * 1024U) {
        err = cudaFuncSetAttribute(gdn_intra_chunk_kernel,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(intra_smem));
        if (err != cudaSuccess)
            return err;
    }
    gdn_intra_chunk_kernel<<<chunk_grid, kIntraThreads, intra_smem, stream>>>(
        ws.q, ws.k, ws.gcum, ws.beta, ws.w, ws.u, ws.qk, p.seq_len, num_chunks, p.head_dim);
    err = cudaGetLastError();
    if (err != cudaSuccess)
        return err;

    const int32_t v_tile = 16;
    const int32_t v_blocks = (p.head_dim + v_tile - 1) / v_tile;
    const dim3 inter_grid(static_cast<unsigned int>(p.num_heads),
                          static_cast<unsigned int>(v_blocks));
    const std::size_t inter_smem =
        (static_cast<std::size_t>(p.head_dim) * v_tile +
         static_cast<std::size_t>(kChunk) * p.head_dim + static_cast<std::size_t>(kChunk) * v_tile +
         static_cast<std::size_t>(kChunk * kChunk) + static_cast<std::size_t>(2 * kChunk)) *
        sizeof(float);
    if (inter_smem > 48U * 1024U) {
        err = cudaFuncSetAttribute(gdn_inter_chunk_kernel,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(inter_smem));
        if (err != cudaSuccess)
            return err;
    }
    gdn_inter_chunk_kernel<<<inter_grid, kInterThreads, inter_smem, stream>>>(
        ws.q, ws.k, ws.w, ws.u, ws.gcum, ws.qk, p.ssm_state_in, ws.qkv_act, p.present_ssm,
        p.seq_len, num_chunks, p.num_heads, p.head_dim, v_tile);
    err = cudaGetLastError();
    if (err != cudaSuccess)
        return err;

    const dim3 norm_grid(static_cast<unsigned int>(p.seq_len),
                         static_cast<unsigned int>(p.num_heads));
    gdn_gated_norm_kernel<ActT><<<norm_grid, kNormThreads, 0, stream>>>(
        ws.qkv_act, z, p.norm_w, out, p.seq_len, p.num_heads, p.head_dim, gate_type, p.eps);
    return cudaGetLastError();
}

} // namespace

std::int64_t gdn_workspace_bytes(std::int64_t max_tokens, std::int32_t conv_dim,
                                 std::int32_t num_heads, std::int32_t head_dim) noexcept {
    WorkspaceLayout layout{};
    if (!compute_workspace_layout(max_tokens, conv_dim, num_heads, head_dim, nullptr, layout))
        return -1;
    return static_cast<std::int64_t>(layout.total_bytes);
}

cudaError_t launch_gdn_forward(const GdnForwardParams& params, cudaStream_t stream) {
    if (params.seq_len <= 0 || params.conv_dim <= 0 || params.d_conv <= 0 ||
        params.num_heads <= 0 || params.num_kv_heads <= 0 || params.head_dim <= 0 ||
        params.num_heads % params.num_kv_heads != 0)
        return cudaErrorInvalidValue;
    const std::int64_t expected_conv_dim =
        (2LL * params.num_kv_heads + params.num_heads) * params.head_dim;
    if (params.conv_dim != expected_conv_dim)
        return cudaErrorInvalidValue;

    switch (params.act_dtype) {
    case GdnActDType::kFloat32:
        return dispatch_typed<float>(params, stream);
    case GdnActDType::kFloat16:
        return dispatch_typed<__half>(params, stream);
    case GdnActDType::kBFloat16:
        return dispatch_typed<__nv_bfloat16>(params, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace trtmc::qwen3_5_moe
