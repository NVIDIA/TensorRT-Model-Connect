/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo_hybrid/runtime/gdn_kernels.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <limits>

namespace trtmc::olmo_hybrid {
namespace {

constexpr std::int32_t kChunkSize = 32;
constexpr std::int32_t kVTile = 32;
constexpr std::int32_t kInterTy = 8;
constexpr std::int32_t kMaxKReg = 32; // supports key_dim up to kInterTy * kMaxKReg = 256
constexpr float kL2Eps = 1e-6F;
constexpr std::size_t kAlign = 256;

std::size_t align_up(std::size_t bytes) noexcept {
    if (bytes > std::numeric_limits<std::size_t>::max() - (kAlign - 1))
        return 0;
    return (bytes + (kAlign - 1)) & ~(kAlign - 1);
}

struct WorkspaceLayout {
    std::size_t qkv_act_off{0};
    std::size_t q_off{0};
    std::size_t k_off{0};
    std::size_t w_off{0};
    std::size_t u_off{0};
    std::size_t g_off{0};
    std::size_t beta_off{0};
    std::size_t a_mat_off{0};
    std::size_t l_mat_off{0};
    std::size_t o_fp32_off{0};
    std::size_t total{0};
};

bool compute_layout(std::int64_t seq_len, std::int32_t num_heads, std::int32_t key_dim,
                    std::int32_t value_dim, WorkspaceLayout& out) noexcept {
    if (seq_len <= 0 || seq_len > INT_MAX || num_heads <= 0 || key_dim <= 0 ||
        key_dim > kInterTy * kMaxKReg || value_dim <= 0)
        return false;
    const std::size_t t = static_cast<std::size_t>(seq_len);
    const std::size_t h = static_cast<std::size_t>(num_heads);
    const std::size_t k = static_cast<std::size_t>(key_dim);
    const std::size_t v = static_cast<std::size_t>(value_dim);
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    if (v > static_cast<std::size_t>(INT_MAX) - 2 * k)
        return false;
    const std::size_t per_head_conv = 2 * k + v;
    if (h > static_cast<std::size_t>(INT_MAX) / per_head_conv)
        return false;
    const std::size_t conv_width = h * per_head_conv;
    if (t > kMaxSize / conv_width || h > kMaxSize / t)
        return false;
    const std::size_t ht = h * t;
    if (ht > kMaxSize / k || ht > kMaxSize / v)
        return false;
    const std::size_t num_chunks = (t + static_cast<std::size_t>(kChunkSize) - 1) / kChunkSize;
    const std::size_t c2 = static_cast<std::size_t>(kChunkSize) * kChunkSize;
    if (h > kMaxSize / num_chunks || (h * num_chunks) > kMaxSize / c2)
        return false;

    auto add = [](std::size_t& cursor, std::size_t count, std::size_t elem_size,
                  std::size_t& offset) -> bool {
        if (count > std::numeric_limits<std::size_t>::max() / elem_size)
            return false;
        const std::size_t aligned = align_up(count * elem_size);
        if (aligned == 0 && count != 0)
            return false;
        if (cursor > std::numeric_limits<std::size_t>::max() - aligned)
            return false;
        offset = cursor;
        cursor += aligned;
        return true;
    };

    std::size_t cursor = 0;
    if (!add(cursor, t * conv_width, sizeof(__nv_bfloat16), out.qkv_act_off) ||
        !add(cursor, ht * k, sizeof(float), out.q_off) ||
        !add(cursor, ht * k, sizeof(float), out.k_off) ||
        !add(cursor, ht * k, sizeof(float), out.w_off) ||
        !add(cursor, ht * v, sizeof(double), out.u_off) ||
        !add(cursor, ht, sizeof(float), out.g_off) ||
        !add(cursor, ht, sizeof(float), out.beta_off) ||
        !add(cursor, h * num_chunks * c2, sizeof(float), out.a_mat_off) ||
        !add(cursor, h * num_chunks * c2, sizeof(float), out.l_mat_off) ||
        !add(cursor, ht * v, sizeof(float), out.o_fp32_off))
        return false;
    out.total = cursor;
    return true;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffffU, val, offset);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffffU, val, offset));
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0)
        shared_warps[warp] = val;
    __syncthreads();
    float out = 0.0F;
    if (warp == 0) {
        out = lane < num_warps ? shared_warps[lane] : 0.0F;
        out = warp_reduce_sum(out);
        if (lane == 0)
            shared_warps[0] = out;
    }
    __syncthreads();
    const float result = shared_warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0)
        shared_warps[warp] = val;
    __syncthreads();
    float out = 0.0F;
    if (warp == 0) {
        out = lane < num_warps ? shared_warps[lane] : 0.0F;
        out = warp_reduce_max(out);
        if (lane == 0)
            shared_warps[0] = out;
    }
    __syncthreads();
    const float result = shared_warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float compute_log_decay(float a_val, float dt_bias, float a_log) {
    const float a = a_val + dt_bias;
    const float abs_a = fabsf(a);
    const float sp = fmaxf(a, 0.0F) + logf(1.0F + expf(-abs_a));
    float log_sp;
    if (a < -8.0F) {
        log_sp = a + logf(1.0F - 0.5F * expf(a));
    } else {
        log_sp = logf(fmaxf(sp, 1e-8F));
    }
    const float log_decay = fminf(log_sp + a_log, 5.0F);
    return -expf(log_decay);
}

__device__ __forceinline__ float compute_beta(float b_val, bool scale_beta) {
    const float sig = 1.0F / (1.0F + expf(-b_val));
    const float rounded = __bfloat162float(__float2bfloat16_rn(sig));
    return scale_beta ? (rounded * 2.0F) : rounded;
}

__global__ void gdn_conv_silu_kernel(const __nv_bfloat16* __restrict__ qkv,
                                     const __nv_bfloat16* __restrict__ conv_state_in,
                                     const __nv_bfloat16* __restrict__ conv_w,
                                     __nv_bfloat16* __restrict__ qkv_act, std::int32_t seq_len,
                                     std::int32_t conv_width, std::int32_t kernel_size) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (c >= conv_width || t >= seq_len)
        return;

    const std::int32_t hist = kernel_size - 1;
    float acc = 0.0F;
    for (std::int32_t j = 0; j < kernel_size; ++j) {
        const std::int32_t r = t + j;
        const __nv_bfloat16 x = r < hist
                                    ? conv_state_in[static_cast<std::size_t>(r) * conv_width + c]
                                    : qkv[static_cast<std::size_t>(r - hist) * conv_width + c];
        const __nv_bfloat16 w = conv_w[static_cast<std::size_t>(j) * conv_width + c];
        acc += __bfloat162float(x) * __bfloat162float(w);
    }
    const float y = __bfloat162float(__float2bfloat16_rn(acc));
    const float act = y / (1.0F + expf(-y));
    qkv_act[static_cast<std::size_t>(t) * conv_width + c] = __float2bfloat16_rn(act);
}

__global__ void gdn_update_conv_state_kernel(const __nv_bfloat16* __restrict__ qkv,
                                             const __nv_bfloat16* __restrict__ conv_state_in,
                                             __nv_bfloat16* __restrict__ present_conv,
                                             std::int32_t seq_len, std::int32_t conv_width,
                                             std::int32_t kernel_size) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::int32_t j = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t hist = kernel_size - 1;
    if (c >= conv_width || j >= hist)
        return;
    const std::int32_t r = seq_len + j;
    const __nv_bfloat16 val = r < hist ? conv_state_in[static_cast<std::size_t>(r) * conv_width + c]
                                       : qkv[static_cast<std::size_t>(r - hist) * conv_width + c];
    present_conv[static_cast<std::size_t>(j) * conv_width + c] = val;
}

__global__ void gdn_prep_tokens_kernel(
    const __nv_bfloat16* __restrict__ qkv_act, const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ b_raw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ ws_q, float* __restrict__ ws_k,
    float* __restrict__ ws_g, float* __restrict__ ws_beta, std::int32_t seq_len,
    std::int32_t num_heads, std::int32_t key_dim, std::int32_t value_dim, bool scale_beta) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (h >= num_heads || t >= seq_len)
        return;

    __shared__ float s_warps[8];
    const std::size_t key_width = static_cast<std::size_t>(num_heads) * key_dim;
    const std::size_t conv_width = 2 * key_width + static_cast<std::size_t>(num_heads) * value_dim;
    const std::size_t row_off = static_cast<std::size_t>(t) * conv_width;
    const std::size_t q_base = row_off + static_cast<std::size_t>(h) * key_dim;
    const std::size_t k_base = row_off + key_width + static_cast<std::size_t>(h) * key_dim;

    float q_max = 0.0F;
    float k_max = 0.0F;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < key_dim;
         d += static_cast<std::int32_t>(blockDim.x)) {
        q_max = fmaxf(q_max, fabsf(__bfloat162float(qkv_act[q_base + d])));
        k_max = fmaxf(k_max, fabsf(__bfloat162float(qkv_act[k_base + d])));
    }
    const float q_scale = fmaxf(block_reduce_max(q_max, s_warps), 1.0F);
    const float k_scale = fmaxf(block_reduce_max(k_max, s_warps), 1.0F);

    float q_sq = 0.0F;
    float k_sq = 0.0F;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < key_dim;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float qs = __bfloat162float(qkv_act[q_base + d]) / q_scale;
        const float ks = __bfloat162float(qkv_act[k_base + d]) / k_scale;
        q_sq += qs * qs;
        k_sq += ks * ks;
    }
    const float q_root_eps = sqrtf(kL2Eps) / q_scale;
    const float k_root_eps = sqrtf(kL2Eps) / k_scale;
    const float q_denom = sqrtf(block_reduce_sum(q_sq, s_warps) + q_root_eps * q_root_eps);
    const float k_denom = sqrtf(block_reduce_sum(k_sq, s_warps) + k_root_eps * k_root_eps);
    const float q_scale_factor = rsqrtf(static_cast<float>(key_dim));

    const std::size_t ht_idx = static_cast<std::size_t>(h) * seq_len + t;
    float* q_dst = ws_q + ht_idx * key_dim;
    float* k_dst = ws_k + ht_idx * key_dim;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < key_dim;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float qn = (__bfloat162float(qkv_act[q_base + d]) / q_scale) / q_denom;
        const float kn = (__bfloat162float(qkv_act[k_base + d]) / k_scale) / k_denom;
        q_dst[d] = __bfloat162float(__float2bfloat16_rn(qn)) * q_scale_factor;
        k_dst[d] = __bfloat162float(__float2bfloat16_rn(kn));
    }

    if (threadIdx.x == 0) {
        const std::size_t ab_idx = static_cast<std::size_t>(t) * num_heads + h;
        ws_g[ht_idx] = compute_log_decay(__bfloat162float(a_raw[ab_idx]), dt_bias[h], a_log[h]);
        ws_beta[ht_idx] = compute_beta(__bfloat162float(b_raw[ab_idx]), scale_beta);
    }
}

__global__ void
gdn_decode_step_kernel(const __nv_bfloat16* __restrict__ qkv_act, const float* __restrict__ ws_q,
                       const float* __restrict__ ws_k, const float* __restrict__ ws_g,
                       const float* __restrict__ ws_beta, const float* __restrict__ state_in,
                       float* __restrict__ ws_o, float* __restrict__ present_state,
                       std::int32_t num_heads, std::int32_t key_dim, std::int32_t value_dim) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.y) * kVTile + threadIdx.x;
    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    if (h >= num_heads)
        return;

    __shared__ float s_red[kInterTy][kVTile];

    const float decay = expf(ws_g[h]);
    const float beta = ws_beta[h];
    const float* q_ptr = ws_q + static_cast<std::size_t>(h) * key_dim;
    const float* k_ptr = ws_k + static_cast<std::size_t>(h) * key_dim;
    const std::size_t state_head_off = static_cast<std::size_t>(h) * key_dim * value_dim;

    float ks_part = 0.0F;
    if (v < value_dim) {
        for (std::int32_t k = ty; k < key_dim; k += kInterTy) {
            const float s_val =
                state_in[state_head_off + static_cast<std::size_t>(k) * value_dim + v] * decay;
            ks_part += k_ptr[k] * s_val;
        }
    }
    s_red[ty][tx] = ks_part;
    __syncthreads();

    double upd = 0.0;
    if (v < value_dim) {
        double ks = 0.0;
        for (std::int32_t i = 0; i < kInterTy; ++i)
            ks += static_cast<double>(s_red[i][tx]);
        const std::size_t v_base = 2 * static_cast<std::size_t>(num_heads) * key_dim +
                                   static_cast<std::size_t>(h) * value_dim;
        const double v_val = static_cast<double>(__bfloat162float(qkv_act[v_base + v]));
        upd = static_cast<double>(beta) * (v_val - ks);
    }
    __syncthreads();

    float o_part = 0.0F;
    if (v < value_dim) {
        for (std::int32_t k = ty; k < key_dim; k += kInterTy) {
            const std::size_t idx = state_head_off + static_cast<std::size_t>(k) * value_dim + v;
            const float s_new =
                static_cast<float>(static_cast<double>(state_in[idx]) * static_cast<double>(decay) +
                                   static_cast<double>(k_ptr[k]) * upd);
            present_state[idx] = s_new;
            o_part += q_ptr[k] * s_new;
        }
    }
    s_red[ty][tx] = o_part;
    __syncthreads();

    if (ty == 0 && v < value_dim) {
        float o_val = 0.0F;
        for (std::int32_t i = 0; i < kInterTy; ++i)
            o_val += s_red[i][tx];
        ws_o[static_cast<std::size_t>(h) * value_dim + v] = o_val;
    }
}

__global__ void gdn_chunk_wy_kernel(const float* __restrict__ ws_q, const float* __restrict__ ws_k,
                                    const float* __restrict__ ws_g,
                                    const float* __restrict__ ws_beta, float* __restrict__ ws_a,
                                    float* __restrict__ ws_l, float* __restrict__ ws_w,
                                    std::int32_t seq_len, std::int32_t num_heads,
                                    std::int32_t key_dim) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t t0 = c * kChunkSize;
    const std::int32_t clen = min(kChunkSize, seq_len - t0);
    if (h >= num_heads || clen <= 0)
        return;

    __shared__ float s_g[kChunkSize];
    __shared__ float s_exp_pref[kChunkSize];
    __shared__ float s_beta[kChunkSize];
    __shared__ float s_m[kChunkSize][kChunkSize];
    __shared__ float s_a[kChunkSize][kChunkSize];

    const std::size_t h_off = static_cast<std::size_t>(h) * seq_len;
    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (std::int32_t i = 0; i < clen; ++i) {
            const float gi = ws_g[h_off + t0 + i];
            s_g[i] = gi;
            sum += static_cast<double>(gi);
            s_exp_pref[i] = static_cast<float>(exp(sum));
            s_beta[i] = ws_beta[h_off + t0 + i];
        }
    }
    __syncthreads();

    const std::size_t num_chunks =
        static_cast<std::size_t>((seq_len + kChunkSize - 1) / kChunkSize);
    const std::size_t mat_base =
        (static_cast<std::size_t>(h) * num_chunks + c) * kChunkSize * kChunkSize;
    float* l_dst = ws_l + mat_base;
    float* a_dst = ws_a + mat_base;

    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < kChunkSize * kChunkSize;
         idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t i = idx / kChunkSize;
        const std::int32_t j = idx % kChunkSize;
        float m_val = 0.0F;
        float l_val = 0.0F;
        if (i < clen && j <= i) {
            const float* qi = ws_q + (h_off + t0 + i) * key_dim;
            const float* ki = ws_k + (h_off + t0 + i) * key_dim;
            const float* kj = ws_k + (h_off + t0 + j) * key_dim;
            // Sum per-token log-decays over (j, i] in FP64 so mixed-magnitude decays within a
            // chunk never lose precision to cancellation or FP32 accumulation rounding.
            double g_interval = 0.0;
            for (std::int32_t m = j + 1; m <= i; ++m)
                g_interval += static_cast<double>(s_g[m]);
            const float decay = static_cast<float>(exp(g_interval));
            float qk = 0.0F;
            float kk = 0.0F;
            for (std::int32_t d = 0; d < key_dim; ++d) {
                const float kjd = kj[d];
                qk += qi[d] * kjd;
                if (j < i)
                    kk += ki[d] * kjd;
            }
            l_val = decay * qk;
            if (j < i)
                m_val = s_beta[i] * decay * kk;
        }
        s_m[i][j] = m_val;
        s_a[i][j] = (i == j && i < clen) ? 1.0F : 0.0F;
        l_dst[idx] = l_val;
    }
    __syncthreads();

    // Forward substitution: solve (I + M) A = I row by row.
    for (std::int32_t i = 1; i < clen; ++i) {
        if (static_cast<std::int32_t>(threadIdx.x) < i) {
            const std::int32_t col = static_cast<std::int32_t>(threadIdx.x);
            float sum = 0.0F;
            for (std::int32_t r = col; r < i; ++r)
                sum += s_m[i][r] * s_a[r][col];
            s_a[i][col] = -sum;
        }
        __syncthreads();
    }

    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < kChunkSize * kChunkSize;
         idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t i = idx / kChunkSize;
        const std::int32_t j = idx % kChunkSize;
        a_dst[idx] = s_a[i][j];
    }

    // Compute W[t0 + i, d] = sum_{j <= i} A[i, j] * (beta[j] * exp(g_cum[j]) * k[t0 + j, d]).
    const std::int32_t total_ik = clen * key_dim;
    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < total_ik;
         idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t i = idx / key_dim;
        const std::int32_t d = idx % key_dim;
        float acc = 0.0F;
        for (std::int32_t j = 0; j <= i; ++j) {
            const float scale = s_beta[j] * s_exp_pref[j];
            acc += s_a[i][j] * scale * ws_k[(h_off + t0 + j) * key_dim + d];
        }
        ws_w[(h_off + t0 + i) * key_dim + d] = acc;
    }
}

__global__ void gdn_compute_u_raw_kernel(const __nv_bfloat16* __restrict__ qkv_act,
                                         const float* __restrict__ ws_a,
                                         const float* __restrict__ ws_beta,
                                         double* __restrict__ ws_u, std::int32_t seq_len,
                                         std::int32_t num_heads, std::int32_t key_dim,
                                         std::int32_t value_dim) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.z) * kVTile + threadIdx.x;
    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    const std::int32_t t0 = c * kChunkSize;
    const std::int32_t clen = min(kChunkSize, seq_len - t0);
    if (h >= num_heads || clen <= 0)
        return;

    __shared__ float s_a[kChunkSize][kChunkSize];
    __shared__ double s_bv[kChunkSize][kVTile];

    const std::size_t num_chunks =
        static_cast<std::size_t>((seq_len + kChunkSize - 1) / kChunkSize);
    const float* a_src =
        ws_a + (static_cast<std::size_t>(h) * num_chunks + c) * kChunkSize * kChunkSize;
    const std::int32_t tid = ty * kVTile + tx;
    for (std::int32_t idx = tid; idx < kChunkSize * kChunkSize; idx += kVTile * kInterTy)
        s_a[idx / kChunkSize][idx % kChunkSize] = a_src[idx];

    const std::size_t key_width = static_cast<std::size_t>(num_heads) * key_dim;
    const std::size_t conv_width = 2 * key_width + static_cast<std::size_t>(num_heads) * value_dim;
    const std::size_t v_col = 2 * key_width + static_cast<std::size_t>(h) * value_dim + v;
    const std::size_t h_off = static_cast<std::size_t>(h) * seq_len;

    for (std::int32_t j = ty; j < clen; j += kInterTy) {
        double val = 0.0;
        if (v < value_dim) {
            const double vj = static_cast<double>(
                __bfloat162float(qkv_act[static_cast<std::size_t>(t0 + j) * conv_width + v_col]));
            val = static_cast<double>(ws_beta[h_off + t0 + j]) * vj;
        }
        s_bv[j][tx] = val;
    }
    __syncthreads();

    if (v < value_dim) {
        for (std::int32_t i = ty; i < clen; i += kInterTy) {
            double acc = 0.0;
            for (std::int32_t j = 0; j <= i; ++j)
                acc += static_cast<double>(s_a[i][j]) * s_bv[j][tx];
            ws_u[(h_off + t0 + i) * value_dim + v] = acc;
        }
    }
}

__global__ void gdn_inter_chunk_kernel(
    const float* __restrict__ ws_q, const float* __restrict__ ws_k, const float* __restrict__ ws_w,
    const double* __restrict__ ws_u, const float* __restrict__ ws_g, const float* __restrict__ ws_l,
    const float* __restrict__ state_in, float* __restrict__ ws_o, float* __restrict__ present_state,
    std::int32_t seq_len, std::int32_t num_heads, std::int32_t key_dim, std::int32_t value_dim) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.y) * kVTile + threadIdx.x;
    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    if (h >= num_heads)
        return;

    __shared__ float s_g[kChunkSize];
    __shared__ float s_exp_pref[kChunkSize];
    __shared__ float s_exp_suf[kChunkSize];
    __shared__ float s_l[kChunkSize][kChunkSize];
    __shared__ double s_unew[kChunkSize][kVTile];
    __shared__ float s_ointer[kChunkSize][kVTile];
    __shared__ float s_red[kInterTy][kVTile];

    float s_reg[kMaxKReg];
    const std::size_t state_head_off = static_cast<std::size_t>(h) * key_dim * value_dim;
    const std::int32_t n_reg = (key_dim - ty + kInterTy - 1) / kInterTy;
    if (v < value_dim) {
        for (std::int32_t r = 0; r < n_reg; ++r) {
            const std::int32_t k = ty + r * kInterTy;
            s_reg[r] = state_in[state_head_off + static_cast<std::size_t>(k) * value_dim + v];
        }
    } else {
        for (std::int32_t r = 0; r < n_reg; ++r)
            s_reg[r] = 0.0F;
    }

    const std::size_t h_off = static_cast<std::size_t>(h) * seq_len;
    const std::int32_t num_chunks = (seq_len + kChunkSize - 1) / kChunkSize;
    const std::int32_t tid = ty * kVTile + tx;

    for (std::int32_t c = 0; c < num_chunks; ++c) {
        const std::int32_t t0 = c * kChunkSize;
        const std::int32_t clen = min(kChunkSize, seq_len - t0);

        if (tid < clen)
            s_g[tid] = ws_g[h_off + t0 + tid];
        const float* l_src =
            ws_l + (static_cast<std::size_t>(h) * num_chunks + c) * kChunkSize * kChunkSize;
        for (std::int32_t idx = tid; idx < kChunkSize * kChunkSize; idx += kVTile * kInterTy)
            s_l[idx / kChunkSize][idx % kChunkSize] = l_src[idx];
        __syncthreads();
        if (tid == 0) {
            double pref = 0.0;
            for (std::int32_t i = 0; i < clen; ++i) {
                pref += static_cast<double>(s_g[i]);
                s_exp_pref[i] = static_cast<float>(exp(pref));
            }
            double suf = 0.0;
            for (std::int32_t i = clen - 1; i >= 0; --i) {
                s_exp_suf[i] = static_cast<float>(exp(suf));
                suf += static_cast<double>(s_g[i]);
            }
        }
        __syncthreads();

        for (std::int32_t i = 0; i < clen; ++i) {
            const std::size_t ht = h_off + t0 + i;
            const float* w_row = ws_w + ht * key_dim;
            const float* q_row = ws_q + ht * key_dim;

            float ws_part = 0.0F;
            float qs_part = 0.0F;
            for (std::int32_t r = 0; r < n_reg; ++r) {
                const std::int32_t k = ty + r * kInterTy;
                const float sr = s_reg[r];
                ws_part += w_row[k] * sr;
                qs_part += q_row[k] * sr;
            }
            s_red[ty][tx] = ws_part;
            __syncthreads();
            if (ty == 0) {
                double ws = 0.0;
                for (std::int32_t p = 0; p < kInterTy; ++p)
                    ws += static_cast<double>(s_red[p][tx]);
                s_unew[i][tx] = v < value_dim ? (ws_u[ht * value_dim + v] - ws) : 0.0;
            }
            __syncthreads();

            s_red[ty][tx] = qs_part;
            __syncthreads();
            if (ty == 0) {
                float qs = 0.0F;
                for (std::int32_t p = 0; p < kInterTy; ++p)
                    qs += s_red[p][tx];
                s_ointer[i][tx] = s_exp_pref[i] * qs;
            }
            __syncthreads();
        }

        if (v < value_dim) {
            for (std::int32_t i = ty; i < clen; i += kInterTy) {
                double intra = 0.0;
                for (std::int32_t j = 0; j <= i; ++j)
                    intra += static_cast<double>(s_l[i][j]) * s_unew[j][tx];
                const std::size_t out_idx =
                    (static_cast<std::size_t>(t0 + i) * num_heads + h) * value_dim + v;
                ws_o[out_idx] = static_cast<float>(static_cast<double>(s_ointer[i][tx]) + intra);
            }
        }

        const double decay_c = static_cast<double>(s_exp_pref[clen - 1]);
        for (std::int32_t r = 0; r < n_reg; ++r) {
            const std::int32_t k = ty + r * kInterTy;
            double acc = 0.0;
            for (std::int32_t i = 0; i < clen; ++i) {
                const double k_dec = static_cast<double>(s_exp_suf[i]) *
                                     static_cast<double>(ws_k[(h_off + t0 + i) * key_dim + k]);
                acc += k_dec * s_unew[i][tx];
            }
            s_reg[r] = static_cast<float>(decay_c * static_cast<double>(s_reg[r]) + acc);
        }
        __syncthreads();
    }

    if (v < value_dim) {
        for (std::int32_t r = 0; r < n_reg; ++r) {
            const std::int32_t k = ty + r * kInterTy;
            present_state[state_head_off + static_cast<std::size_t>(k) * value_dim + v] = s_reg[r];
        }
    }
}

__global__ void gdn_norm_gate_kernel(const float* __restrict__ ws_o,
                                     const __nv_bfloat16* __restrict__ gate,
                                     const float* __restrict__ norm_w,
                                     __nv_bfloat16* __restrict__ out, std::int32_t seq_len,
                                     std::int32_t num_heads, std::int32_t value_dim,
                                     float norm_eps) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (h >= num_heads || t >= seq_len)
        return;

    __shared__ float s_warps[8];
    const std::size_t base = (static_cast<std::size_t>(t) * num_heads + h) * value_dim;

    // Match graph.py: cast recurrent output to BF16, then overflow-safe RMSNorm with
    // round_before_scale=True, then multiply by FP32 SiLU(gate) and cast to BF16.
    float max_abs = 0.0F;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < value_dim;
         v += static_cast<std::int32_t>(blockDim.x)) {
        const float x = __bfloat162float(__float2bfloat16_rn(ws_o[base + v]));
        max_abs = fmaxf(max_abs, fabsf(x));
    }
    const float scale = fmaxf(block_reduce_max(max_abs, s_warps), 1.0F);

    float sum_sq = 0.0F;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < value_dim;
         v += static_cast<std::int32_t>(blockDim.x)) {
        const float x = __bfloat162float(__float2bfloat16_rn(ws_o[base + v])) / scale;
        sum_sq += x * x;
    }
    const float mean_sq = block_reduce_sum(sum_sq, s_warps) / static_cast<float>(value_dim);
    const float root_eps = sqrtf(norm_eps) / scale;
    const float denom = sqrtf(mean_sq + root_eps * root_eps);

    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < value_dim;
         v += static_cast<std::int32_t>(blockDim.x)) {
        const float x = __bfloat162float(__float2bfloat16_rn(ws_o[base + v]));
        const float normed = (x / scale) / denom;
        const float normed_bf16 = __bfloat162float(__float2bfloat16_rn(normed));
        const float scaled = __bfloat162float(__float2bfloat16_rn(normed_bf16 * norm_w[v]));
        const float g = __bfloat162float(gate[base + v]);
        const float silu_g = g / (1.0F + expf(-g));
        out[base + v] = __float2bfloat16_rn(scaled * silu_g);
    }
}

} // namespace

std::int64_t gdn_workspace_bytes(std::int64_t max_tokens, std::int32_t num_heads,
                                 std::int32_t key_dim, std::int32_t value_dim) noexcept {
    WorkspaceLayout layout{};
    if (!compute_layout(max_tokens, num_heads, key_dim, value_dim, layout) ||
        layout.total > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        return -1;
    return static_cast<std::int64_t>(layout.total);
}

cudaError_t launch_gdn_forward(const GdnForwardParams& params, cudaStream_t stream) noexcept {
    if (params.key_dim > kInterTy * kMaxKReg)
        return cudaErrorInvalidValue;

    WorkspaceLayout layout{};
    if (!compute_layout(params.seq_len, params.num_heads, params.key_dim, params.value_dim,
                        layout) ||
        params.workspace_bytes < layout.total)
        return cudaErrorInvalidValue;

    auto* ws = static_cast<std::uint8_t*>(params.workspace);
    auto* ws_qkv_act = reinterpret_cast<__nv_bfloat16*>(ws + layout.qkv_act_off);
    auto* ws_q = reinterpret_cast<float*>(ws + layout.q_off);
    auto* ws_k = reinterpret_cast<float*>(ws + layout.k_off);
    auto* ws_w = reinterpret_cast<float*>(ws + layout.w_off);
    auto* ws_u = reinterpret_cast<double*>(ws + layout.u_off);
    auto* ws_g = reinterpret_cast<float*>(ws + layout.g_off);
    auto* ws_beta = reinterpret_cast<float*>(ws + layout.beta_off);
    auto* ws_a = reinterpret_cast<float*>(ws + layout.a_mat_off);
    auto* ws_l = reinterpret_cast<float*>(ws + layout.l_mat_off);
    auto* ws_o = reinterpret_cast<float*>(ws + layout.o_fp32_off);

    const auto* qkv = static_cast<const __nv_bfloat16*>(params.qkv);
    const auto* gate = static_cast<const __nv_bfloat16*>(params.gate);
    const auto* a_raw = static_cast<const __nv_bfloat16*>(params.a_raw);
    const auto* b_raw = static_cast<const __nv_bfloat16*>(params.b_raw);
    const auto* conv_state_in = static_cast<const __nv_bfloat16*>(params.conv_state_in);
    const auto* conv_w = static_cast<const __nv_bfloat16*>(params.conv_w);
    auto* out = static_cast<__nv_bfloat16*>(params.out);
    auto* present_conv = static_cast<__nv_bfloat16*>(params.present_conv);

    const std::int32_t conv_width = params.num_heads * (2 * params.key_dim + params.value_dim);
    const dim3 conv_grid(static_cast<unsigned int>((conv_width + 255) / 256),
                         static_cast<unsigned int>(params.seq_len));
    gdn_conv_silu_kernel<<<conv_grid, 256, 0, stream>>>(
        qkv, conv_state_in, conv_w, ws_qkv_act, params.seq_len, conv_width, params.kernel_size);

    const dim3 state_grid(static_cast<unsigned int>((conv_width + 255) / 256),
                          static_cast<unsigned int>(params.kernel_size - 1));
    gdn_update_conv_state_kernel<<<state_grid, 256, 0, stream>>>(
        qkv, conv_state_in, present_conv, params.seq_len, conv_width, params.kernel_size);

    const dim3 prep_grid(static_cast<unsigned int>(params.num_heads),
                         static_cast<unsigned int>(params.seq_len));
    gdn_prep_tokens_kernel<<<prep_grid, 256, 0, stream>>>(
        ws_qkv_act, a_raw, b_raw, params.a_log, params.dt_bias, ws_q, ws_k, ws_g, ws_beta,
        params.seq_len, params.num_heads, params.key_dim, params.value_dim, params.scale_beta);

    const unsigned int v_tiles =
        static_cast<unsigned int>((params.value_dim + kVTile - 1) / kVTile);
    if (params.seq_len == 1) {
        const dim3 dec_grid(static_cast<unsigned int>(params.num_heads), v_tiles);
        const dim3 dec_block(kVTile, kInterTy);
        gdn_decode_step_kernel<<<dec_grid, dec_block, 0, stream>>>(
            ws_qkv_act, ws_q, ws_k, ws_g, ws_beta, params.state_in, ws_o, params.present_state,
            params.num_heads, params.key_dim, params.value_dim);
    } else {
        const unsigned int num_chunks =
            static_cast<unsigned int>((params.seq_len + kChunkSize - 1) / kChunkSize);
        const dim3 wy_grid(static_cast<unsigned int>(params.num_heads), num_chunks);
        gdn_chunk_wy_kernel<<<wy_grid, 256, 0, stream>>>(ws_q, ws_k, ws_g, ws_beta, ws_a, ws_l,
                                                         ws_w, params.seq_len, params.num_heads,
                                                         params.key_dim);

        const dim3 u_grid(static_cast<unsigned int>(params.num_heads), num_chunks, v_tiles);
        const dim3 u_block(kVTile, kInterTy);
        gdn_compute_u_raw_kernel<<<u_grid, u_block, 0, stream>>>(ws_qkv_act, ws_a, ws_beta, ws_u,
                                                                 params.seq_len, params.num_heads,
                                                                 params.key_dim, params.value_dim);

        const dim3 inter_grid(static_cast<unsigned int>(params.num_heads), v_tiles);
        const dim3 inter_block(kVTile, kInterTy);
        gdn_inter_chunk_kernel<<<inter_grid, inter_block, 0, stream>>>(
            ws_q, ws_k, ws_w, ws_u, ws_g, ws_l, params.state_in, ws_o, params.present_state,
            params.seq_len, params.num_heads, params.key_dim, params.value_dim);
    }

    const dim3 norm_grid(static_cast<unsigned int>(params.num_heads),
                         static_cast<unsigned int>(params.seq_len));
    gdn_norm_gate_kernel<<<norm_grid, 256, 0, stream>>>(ws_o, gate, params.norm_w, out,
                                                        params.seq_len, params.num_heads,
                                                        params.value_dim, params.norm_eps);

    return cudaGetLastError();
}

} // namespace trtmc::olmo_hybrid
