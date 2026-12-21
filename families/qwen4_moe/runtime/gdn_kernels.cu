/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen4_moe/runtime/gdn_kernels.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace trtmc::qwen4_moe {
namespace {

constexpr int kBlockThreads = 128;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
constexpr int kVTile = 16;
constexpr int kMaxPreloadKernel = 8;

__device__ __forceinline__ float bf16_to_f32(std::uint16_t raw) {
    return __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float value) {
    return __bfloat16_as_ushort(__float2bfloat16(value));
}

__device__ __forceinline__ float round_bf16(float value) {
    return bf16_to_f32(f32_to_bf16(value));
}

__device__ __forceinline__ float safe_sigmoid(float x) {
    if (x >= 0.0F) {
        const float e = expf(-x);
        return 1.0F / (1.0F + e);
    }
    const float e = expf(x);
    return e / (1.0F + e);
}

__device__ __forceinline__ float safe_softplus(float x) {
    return fmaxf(x, 0.0F) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ float silu_bf16(float conv_val) {
    const float c = round_bf16(conv_val);
    return round_bf16(c * safe_sigmoid(c));
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xFFFFFFFFU, value, offset);
    return value;
}

__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
    return value;
}

__device__ __forceinline__ float read_seq_bf16(const std::uint16_t* history,
                                               const std::uint16_t* qkv, int pos, int hist_len,
                                               int conv_dim, int channel) {
    if (pos < hist_len) {
        return bf16_to_f32(
            history[static_cast<std::size_t>(pos) * static_cast<std::size_t>(conv_dim) +
                    static_cast<std::size_t>(channel)]);
    }
    return bf16_to_f32(
        qkv[static_cast<std::size_t>(pos - hist_len) * static_cast<std::size_t>(conv_dim) +
            static_cast<std::size_t>(channel)]);
}

__global__ void gdn_update_history_kernel(const std::uint16_t* __restrict__ history,
                                          const std::uint16_t* __restrict__ qkv,
                                          std::uint16_t* __restrict__ new_history, int seq_len,
                                          int hist_len, int conv_dim) {
    const std::size_t total =
        static_cast<std::size_t>(hist_len) * static_cast<std::size_t>(conv_dim);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx >= total)
        return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(conv_dim));
    const int col = static_cast<int>(idx % static_cast<std::size_t>(conv_dim));
    const int src_pos = seq_len + row;
    if (src_pos < hist_len) {
        new_history[idx] =
            history[static_cast<std::size_t>(src_pos) * static_cast<std::size_t>(conv_dim) +
                    static_cast<std::size_t>(col)];
    } else {
        new_history[idx] =
            qkv[static_cast<std::size_t>(src_pos - hist_len) * static_cast<std::size_t>(conv_dim) +
                static_cast<std::size_t>(col)];
    }
}

__global__ void gdn_recurrence_k128_kernel(
    const std::uint16_t* __restrict__ qkv, const float* __restrict__ a_proj,
    const float* __restrict__ b_raw, const std::uint16_t* __restrict__ history,
    const float* __restrict__ conv_w, const float* __restrict__ neg_exp_a,
    const float* __restrict__ dt_bias, const float* __restrict__ state,
    std::uint16_t* __restrict__ out, float* __restrict__ new_state, int seq_len, int k_heads,
    int v_heads, int k_dim, int v_dim, int kernel_size) {
    const int h = static_cast<int>(blockIdx.x);
    const int v0 = static_cast<int>(blockIdx.y) * kVTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int rep = v_heads / k_heads;
    const int kh = h / rep;
    const int key_total = k_heads * k_dim;
    const int val_total = v_heads * v_dim;
    const int conv_dim = 2 * key_total + val_total;
    const int hist_len = kernel_size - 1;
    const float inv_sqrt_kdim = rsqrtf(static_cast<float>(k_dim));

    const int c_q = kh * k_dim + tid;
    const int c_k = key_total + kh * k_dim + tid;
    const int v_col = v0 + tid;
    const int c_v = 2 * key_total + h * v_dim + v_col;
    const bool active_k = tid < k_dim;
    const bool active_v = (tid < kVTile) && (v_col < v_dim);

    const float neg_exp_a_h = neg_exp_a[h];
    const float dt_bias_h = dt_bias[h];

    float w_q[kMaxPreloadKernel];
    float w_k[kMaxPreloadKernel];
    float w_v[kMaxPreloadKernel];
    const bool preload_w = kernel_size <= kMaxPreloadKernel;
    if (preload_w) {
        for (int j = 0; j < kernel_size; ++j) {
            w_q[j] = active_k ? conv_w[static_cast<std::size_t>(c_q) * kernel_size + j] : 0.0F;
            w_k[j] = active_k ? conv_w[static_cast<std::size_t>(c_k) * kernel_size + j] : 0.0F;
            w_v[j] = active_v ? conv_w[static_cast<std::size_t>(c_v) * kernel_size + j] : 0.0F;
        }
    }

    const std::size_t state_row_offset =
        (static_cast<std::size_t>(h) * static_cast<std::size_t>(k_dim) +
         static_cast<std::size_t>(tid)) *
            static_cast<std::size_t>(v_dim) +
        static_cast<std::size_t>(v0);

    float s_reg[kVTile];
#pragma unroll
    for (int j = 0; j < kVTile; ++j)
        s_reg[j] = 0.0F;

    if (active_k) {
        const float* src = state + state_row_offset;
        const bool vec4 = ((v_dim & 3) == 0) && (v0 + kVTile <= v_dim) &&
                          ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U);
        if (vec4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
#pragma unroll
            for (int j = 0; j < kVTile / 4; ++j) {
                const float4 val = src4[j];
                s_reg[j * 4 + 0] = val.x;
                s_reg[j * 4 + 1] = val.y;
                s_reg[j * 4 + 2] = val.z;
                s_reg[j * 4 + 3] = val.w;
            }
        } else {
#pragma unroll
            for (int j = 0; j < kVTile; ++j) {
                if (v0 + j < v_dim)
                    s_reg[j] = src[j];
            }
        }
    }

    __shared__ float sh_v[kVTile];
    __shared__ float sh_delta[kVTile];
    __shared__ float sh_red[kWarpsPerBlock][kVTile];
    __shared__ float sh_wmax_q[kWarpsPerBlock];
    __shared__ float sh_wmax_k[kWarpsPerBlock];
    __shared__ float sh_wsum_q[kWarpsPerBlock];
    __shared__ float sh_wsum_k[kWarpsPerBlock];
    __shared__ float sh_beta;
    __shared__ float sh_decay;

    for (int t = 0; t < seq_len; ++t) {
        float q_act = 0.0F;
        float k_act = 0.0F;
        if (active_k) {
            float acc_q = 0.0F;
            float acc_k = 0.0F;
            if (preload_w) {
                for (int j = 0; j < kernel_size; ++j) {
                    acc_q = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_q),
                                 w_q[j], acc_q);
                    acc_k = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_k),
                                 w_k[j], acc_k);
                }
            } else {
                const float* wq_ptr = conv_w + static_cast<std::size_t>(c_q) * kernel_size;
                const float* wk_ptr = conv_w + static_cast<std::size_t>(c_k) * kernel_size;
                for (int j = 0; j < kernel_size; ++j) {
                    acc_q = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_q),
                                 wq_ptr[j], acc_q);
                    acc_k = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_k),
                                 wk_ptr[j], acc_k);
                }
            }
            q_act = silu_bf16(acc_q);
            k_act = silu_bf16(acc_k);
        }

        if (tid < kVTile) {
            if (active_v) {
                float acc_v = 0.0F;
                if (preload_w) {
                    for (int j = 0; j < kernel_size; ++j) {
                        acc_v = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_v),
                                     w_v[j], acc_v);
                    }
                } else {
                    const float* wv_ptr = conv_w + static_cast<std::size_t>(c_v) * kernel_size;
                    for (int j = 0; j < kernel_size; ++j) {
                        acc_v = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_v),
                                     wv_ptr[j], acc_v);
                    }
                }
                sh_v[tid] = silu_bf16(acc_v);
            } else {
                sh_v[tid] = 0.0F;
            }
        }

        if (tid == 0) {
            const std::size_t gate_idx =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(v_heads) +
                static_cast<std::size_t>(h);
            sh_beta = safe_sigmoid(b_raw[gate_idx]);
            const float a = a_proj[gate_idx] + dt_bias_h;
            sh_decay = expf(neg_exp_a_h * safe_softplus(a));
        }

        const float mq = warp_reduce_max(fabsf(q_act));
        const float mk = warp_reduce_max(fabsf(k_act));
        if (lane == 0) {
            sh_wmax_q[warp_id] = mq;
            sh_wmax_k[warp_id] = mk;
        }
        __syncthreads();

        const float max_q =
            fmaxf(fmaxf(sh_wmax_q[0], sh_wmax_q[1]), fmaxf(sh_wmax_q[2], sh_wmax_q[3]));
        const float max_k =
            fmaxf(fmaxf(sh_wmax_k[0], sh_wmax_k[1]), fmaxf(sh_wmax_k[2], sh_wmax_k[3]));
        const float scale_q = (max_q > 1.0e18F) ? (1.0F / max_q) : 1.0F;
        const float scale_k = (max_k > 1.0e18F) ? (1.0F / max_k) : 1.0F;

        const float qs = q_act * scale_q;
        const float ks = k_act * scale_k;
        const float sq = warp_reduce_sum(qs * qs);
        const float sk = warp_reduce_sum(ks * ks);
        if (lane == 0) {
            sh_wsum_q[warp_id] = sq;
            sh_wsum_k[warp_id] = sk;
        }
        __syncthreads();

        const float sum_q = sh_wsum_q[0] + sh_wsum_q[1] + sh_wsum_q[2] + sh_wsum_q[3];
        const float sum_k = sh_wsum_k[0] + sh_wsum_k[1] + sh_wsum_k[2] + sh_wsum_k[3];
        const float inv_norm_q = rsqrtf(sum_q + 1.0e-6F * scale_q * scale_q) * scale_q;
        const float inv_norm_k = rsqrtf(sum_k + 1.0e-6F * scale_k * scale_k) * scale_k;

        const float q_norm = active_k ? (q_act * inv_norm_q * inv_sqrt_kdim) : 0.0F;
        const float k_norm = active_k ? (k_act * inv_norm_k) : 0.0F;
        const float decay = sh_decay;
        const float beta = sh_beta;

#pragma unroll
        for (int j = 0; j < kVTile; ++j) {
            s_reg[j] *= decay;
            const float p = warp_reduce_sum(s_reg[j] * k_norm);
            if (lane == 0)
                sh_red[warp_id][j] = p;
        }
        __syncthreads();

        if (tid < kVTile) {
            if (active_v) {
                const float prev =
                    sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
                sh_delta[tid] = (sh_v[tid] - prev) * beta;
            } else {
                sh_delta[tid] = 0.0F;
            }
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < kVTile; ++j) {
            s_reg[j] = fmaf(k_norm, sh_delta[j], s_reg[j]);
            const float p = warp_reduce_sum(s_reg[j] * q_norm);
            if (lane == 0)
                sh_red[warp_id][j] = p;
        }
        __syncthreads();

        if (active_v) {
            const float y = sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
            out[static_cast<std::size_t>(t) * static_cast<std::size_t>(val_total) +
                static_cast<std::size_t>(h) * static_cast<std::size_t>(v_dim) +
                static_cast<std::size_t>(v_col)] = f32_to_bf16(y);
        }
        __syncthreads();
    }

    if (active_k) {
        float* dst = new_state + state_row_offset;
        const bool vec4 = ((v_dim & 3) == 0) && (v0 + kVTile <= v_dim) &&
                          ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U);
        if (vec4) {
            float4* dst4 = reinterpret_cast<float4*>(dst);
#pragma unroll
            for (int j = 0; j < kVTile / 4; ++j) {
                dst4[j] = make_float4(s_reg[j * 4 + 0], s_reg[j * 4 + 1], s_reg[j * 4 + 2],
                                      s_reg[j * 4 + 3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < kVTile; ++j) {
                if (v0 + j < v_dim)
                    dst[j] = s_reg[j];
            }
        }
    }
}

__global__ void
gdn_recurrence_general_kernel(const std::uint16_t* __restrict__ qkv,
                              const float* __restrict__ a_proj, const float* __restrict__ b_raw,
                              const std::uint16_t* __restrict__ history,
                              const float* __restrict__ conv_w, const float* __restrict__ neg_exp_a,
                              const float* __restrict__ dt_bias, std::uint16_t* __restrict__ out,
                              float* __restrict__ state_inout, int seq_len, int k_heads,
                              int v_heads, int k_dim, int v_dim, int kernel_size) {
    extern __shared__ float dyn_sh[];
    float* sh_q = dyn_sh;
    float* sh_k = dyn_sh + k_dim;

    const int h = static_cast<int>(blockIdx.x);
    const int v0 = static_cast<int>(blockIdx.y) * kVTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int rep = v_heads / k_heads;
    const int kh = h / rep;
    const int key_total = k_heads * k_dim;
    const int val_total = v_heads * v_dim;
    const int conv_dim = 2 * key_total + val_total;
    const int hist_len = kernel_size - 1;
    const float inv_sqrt_kdim = rsqrtf(static_cast<float>(k_dim));
    const float neg_exp_a_h = neg_exp_a[h];
    const float dt_bias_h = dt_bias[h];

    const int v_col = v0 + tid;
    const bool active_v = (tid < kVTile) && (v_col < v_dim);
    float* head_state = state_inout + static_cast<std::size_t>(h) *
                                          static_cast<std::size_t>(k_dim) *
                                          static_cast<std::size_t>(v_dim);

    __shared__ float sh_v[kVTile];
    __shared__ float sh_delta[kVTile];
    __shared__ float sh_red[kWarpsPerBlock][kVTile];
    __shared__ float sh_wmax_q[kWarpsPerBlock];
    __shared__ float sh_wmax_k[kWarpsPerBlock];
    __shared__ float sh_wsum_q[kWarpsPerBlock];
    __shared__ float sh_wsum_k[kWarpsPerBlock];
    __shared__ float sh_beta;
    __shared__ float sh_decay;

    for (int t = 0; t < seq_len; ++t) {
        float local_max_q = 0.0F;
        float local_max_k = 0.0F;
        for (int ki = tid; ki < k_dim; ki += kBlockThreads) {
            const int c_q = kh * k_dim + ki;
            const int c_k = key_total + kh * k_dim + ki;
            const float* wq_ptr = conv_w + static_cast<std::size_t>(c_q) * kernel_size;
            const float* wk_ptr = conv_w + static_cast<std::size_t>(c_k) * kernel_size;
            float acc_q = 0.0F;
            float acc_k = 0.0F;
            for (int j = 0; j < kernel_size; ++j) {
                acc_q = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_q), wq_ptr[j],
                             acc_q);
                acc_k = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_k), wk_ptr[j],
                             acc_k);
            }
            const float qa = silu_bf16(acc_q);
            const float ka = silu_bf16(acc_k);
            sh_q[ki] = qa;
            sh_k[ki] = ka;
            local_max_q = fmaxf(local_max_q, fabsf(qa));
            local_max_k = fmaxf(local_max_k, fabsf(ka));
        }

        if (tid < kVTile) {
            if (active_v) {
                const int c_v = 2 * key_total + h * v_dim + v_col;
                const float* wv_ptr = conv_w + static_cast<std::size_t>(c_v) * kernel_size;
                float acc_v = 0.0F;
                for (int j = 0; j < kernel_size; ++j) {
                    acc_v = fmaf(read_seq_bf16(history, qkv, t + j, hist_len, conv_dim, c_v),
                                 wv_ptr[j], acc_v);
                }
                sh_v[tid] = silu_bf16(acc_v);
            } else {
                sh_v[tid] = 0.0F;
            }
        }
        if (tid == 0) {
            const std::size_t gate_idx =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(v_heads) +
                static_cast<std::size_t>(h);
            sh_beta = safe_sigmoid(b_raw[gate_idx]);
            const float a = a_proj[gate_idx] + dt_bias_h;
            sh_decay = expf(neg_exp_a_h * safe_softplus(a));
        }

        const float mq = warp_reduce_max(local_max_q);
        const float mk = warp_reduce_max(local_max_k);
        if (lane == 0) {
            sh_wmax_q[warp_id] = mq;
            sh_wmax_k[warp_id] = mk;
        }
        __syncthreads();

        const float safe_k_limit = inv_sqrt_kdim * 1.0e18F;
        const float max_q =
            fmaxf(fmaxf(sh_wmax_q[0], sh_wmax_q[1]), fmaxf(sh_wmax_q[2], sh_wmax_q[3]));
        const float max_k =
            fmaxf(fmaxf(sh_wmax_k[0], sh_wmax_k[1]), fmaxf(sh_wmax_k[2], sh_wmax_k[3]));
        const float scale_q = (max_q > safe_k_limit) ? (1.0F / max_q) : 1.0F;
        const float scale_k = (max_k > safe_k_limit) ? (1.0F / max_k) : 1.0F;

        float local_sum_q = 0.0F;
        float local_sum_k = 0.0F;
        for (int ki = tid; ki < k_dim; ki += kBlockThreads) {
            const float qs = sh_q[ki] * scale_q;
            const float ks = sh_k[ki] * scale_k;
            local_sum_q = fmaf(qs, qs, local_sum_q);
            local_sum_k = fmaf(ks, ks, local_sum_k);
        }
        const float sq = warp_reduce_sum(local_sum_q);
        const float sk = warp_reduce_sum(local_sum_k);
        if (lane == 0) {
            sh_wsum_q[warp_id] = sq;
            sh_wsum_k[warp_id] = sk;
        }
        __syncthreads();

        const float sum_q = sh_wsum_q[0] + sh_wsum_q[1] + sh_wsum_q[2] + sh_wsum_q[3];
        const float sum_k = sh_wsum_k[0] + sh_wsum_k[1] + sh_wsum_k[2] + sh_wsum_k[3];
        const float q_inv_scaled = rsqrtf(sum_q + 1.0e-6F * scale_q * scale_q) * inv_sqrt_kdim;
        const float k_inv_scaled = rsqrtf(sum_k + 1.0e-6F * scale_k * scale_k);
        for (int ki = tid; ki < k_dim; ki += kBlockThreads) {
            sh_q[ki] = (sh_q[ki] * scale_q) * q_inv_scaled;
            sh_k[ki] = (sh_k[ki] * scale_k) * k_inv_scaled;
        }
        __syncthreads();

        const float decay = sh_decay;
        const float beta = sh_beta;

        float prev_acc[kVTile];
#pragma unroll
        for (int j = 0; j < kVTile; ++j)
            prev_acc[j] = 0.0F;

        for (int ki = tid; ki < k_dim; ki += kBlockThreads) {
            const float kn = sh_k[ki];
            float* row = head_state + static_cast<std::size_t>(ki) * v_dim + v0;
#pragma unroll
            for (int j = 0; j < kVTile; ++j) {
                if (v0 + j < v_dim) {
                    const float decayed = row[j] * decay;
                    row[j] = decayed;
                    prev_acc[j] = fmaf(decayed, kn, prev_acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kVTile; ++j) {
            const float p = warp_reduce_sum(prev_acc[j]);
            if (lane == 0)
                sh_red[warp_id][j] = p;
        }
        __syncthreads();

        if (tid < kVTile) {
            if (active_v) {
                const float prev =
                    sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
                sh_delta[tid] = (sh_v[tid] - prev) * beta;
            } else {
                sh_delta[tid] = 0.0F;
            }
        }
        __syncthreads();

        float y_acc[kVTile];
#pragma unroll
        for (int j = 0; j < kVTile; ++j)
            y_acc[j] = 0.0F;

        for (int ki = tid; ki < k_dim; ki += kBlockThreads) {
            const float kn = sh_k[ki];
            const float qn = sh_q[ki];
            float* row = head_state + static_cast<std::size_t>(ki) * v_dim + v0;
#pragma unroll
            for (int j = 0; j < kVTile; ++j) {
                if (v0 + j < v_dim) {
                    const float updated = fmaf(kn, sh_delta[j], row[j]);
                    row[j] = updated;
                    y_acc[j] = fmaf(updated, qn, y_acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kVTile; ++j) {
            const float p = warp_reduce_sum(y_acc[j]);
            if (lane == 0)
                sh_red[warp_id][j] = p;
        }
        __syncthreads();

        if (active_v) {
            const float y = sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
            out[static_cast<std::size_t>(t) * static_cast<std::size_t>(val_total) +
                static_cast<std::size_t>(h) * static_cast<std::size_t>(v_dim) +
                static_cast<std::size_t>(v_col)] = f32_to_bf16(y);
        }
        __syncthreads();
    }
}

__global__ void gdn_gated_rmsnorm_inplace_kernel(std::uint16_t* __restrict__ out,
                                                 const float* __restrict__ z,
                                                 const float* __restrict__ norm_w, int v_heads,
                                                 int v_dim, int gate_type, float eps) {
    const std::size_t row_idx = static_cast<std::size_t>(blockIdx.x);
    const std::size_t base = row_idx * static_cast<std::size_t>(v_dim);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_wmax[kWarpsPerBlock];
    __shared__ float sh_wsum[kWarpsPerBlock];

    float local_max = 0.0F;
    for (int j = tid; j < v_dim; j += kBlockThreads) {
        const float y = bf16_to_f32(out[base + static_cast<std::size_t>(j)]);
        local_max = fmaxf(local_max, fabsf(y));
    }
    const float wmax = warp_reduce_max(local_max);
    if (lane == 0)
        sh_wmax[warp_id] = wmax;
    __syncthreads();

    const float safe_v_limit = rsqrtf(static_cast<float>(v_dim)) * 1.0e18F;
    const float max_abs = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
    const float scale = (max_abs > safe_v_limit) ? (1.0F / max_abs) : 1.0F;

    float local_sum = 0.0F;
    for (int j = tid; j < v_dim; j += kBlockThreads) {
        const float ys = bf16_to_f32(out[base + static_cast<std::size_t>(j)]) * scale;
        local_sum = fmaf(ys, ys, local_sum);
    }
    const float wsum = warp_reduce_sum(local_sum);
    if (lane == 0)
        sh_wsum[warp_id] = wsum;
    __syncthreads();

    const float mean_sq =
        (sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3]) / static_cast<float>(v_dim);
    const float inv_rms_scaled = rsqrtf(mean_sq + eps * scale * scale);

    for (int j = tid; j < v_dim; j += kBlockThreads) {
        const std::size_t idx = base + static_cast<std::size_t>(j);
        const float ys = bf16_to_f32(out[idx]) * scale;
        const float zv = z[idx];
        const float gate = (gate_type == static_cast<int>(GdnGateType::kSigmoid))
                               ? safe_sigmoid(zv)
                               : (zv * safe_sigmoid(zv));
        const float gated = (ys * inv_rms_scaled) * norm_w[j] * gate;
        out[idx] = f32_to_bf16(gated);
    }
    (void)v_heads;
}

} // namespace

cudaError_t launch_gdn_forward(const GdnForwardParams& params, cudaStream_t stream) noexcept {
    if (params.seq_len <= 0 || params.k_heads <= 0 || params.v_heads <= 0 ||
        params.v_heads % params.k_heads != 0 || params.k_dim <= 0 || params.v_dim <= 0 ||
        params.kernel_size < 2) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t val_total_64 =
        static_cast<std::int64_t>(params.v_heads) * static_cast<std::int64_t>(params.v_dim);
    const std::int64_t qk_total_64 =
        2LL * static_cast<std::int64_t>(params.k_heads) * static_cast<std::int64_t>(params.k_dim);
    if (val_total_64 > INT_MAX || qk_total_64 > INT_MAX - val_total_64 ||
        static_cast<std::int64_t>(params.seq_len) * static_cast<std::int64_t>(params.v_heads) >
            INT_MAX) {
        return cudaErrorInvalidValue;
    }
    const int hist_len = params.kernel_size - 1;
    const int conv_dim = static_cast<int>(qk_total_64 + val_total_64);
    const std::size_t hist_elems =
        static_cast<std::size_t>(hist_len) * static_cast<std::size_t>(conv_dim);
    const std::size_t hist_blocks_u = (hist_elems + 255U) / 256U;
    if (hist_blocks_u > static_cast<std::size_t>(INT_MAX))
        return cudaErrorInvalidValue;
    const int hist_blocks = static_cast<int>(hist_blocks_u);
    gdn_update_history_kernel<<<hist_blocks, 256, 0, stream>>>(
        params.history, params.qkv, params.new_history, params.seq_len, hist_len, conv_dim);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;

    const int v_tiles = (params.v_dim + kVTile - 1) / kVTile;
    const dim3 rec_grid(static_cast<unsigned int>(params.v_heads),
                        static_cast<unsigned int>(v_tiles));
    if (params.k_dim <= kBlockThreads) {
        gdn_recurrence_k128_kernel<<<rec_grid, kBlockThreads, 0, stream>>>(
            params.qkv, params.a_proj, params.b_raw, params.history, params.conv_w,
            params.neg_exp_a, params.dt_bias, params.state, params.out, params.new_state,
            params.seq_len, params.k_heads, params.v_heads, params.k_dim, params.v_dim,
            params.kernel_size);
    } else {
        const std::size_t state_bytes = static_cast<std::size_t>(params.v_heads) *
                                        static_cast<std::size_t>(params.k_dim) *
                                        static_cast<std::size_t>(params.v_dim) * sizeof(float);
        status = cudaMemcpyAsync(params.new_state, params.state, state_bytes,
                                 cudaMemcpyDeviceToDevice, stream);
        if (status != cudaSuccess)
            return status;
        const std::size_t shmem_bytes = static_cast<std::size_t>(2 * params.k_dim) * sizeof(float);
        gdn_recurrence_general_kernel<<<rec_grid, kBlockThreads, shmem_bytes, stream>>>(
            params.qkv, params.a_proj, params.b_raw, params.history, params.conv_w,
            params.neg_exp_a, params.dt_bias, params.out, params.new_state, params.seq_len,
            params.k_heads, params.v_heads, params.k_dim, params.v_dim, params.kernel_size);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;

    const int norm_blocks = params.seq_len * params.v_heads;
    gdn_gated_rmsnorm_inplace_kernel<<<norm_blocks, kBlockThreads, 0, stream>>>(
        params.out, params.z, params.norm_w, params.v_heads, params.v_dim,
        static_cast<int>(params.gate_type), params.eps);
    return cudaGetLastError();
}

} // namespace trtmc::qwen4_moe
