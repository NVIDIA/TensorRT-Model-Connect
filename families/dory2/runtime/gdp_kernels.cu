/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dory2/runtime/gdp_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <limits>

namespace trtmc::dory2 {
namespace {

constexpr std::int32_t kChunkSize = 32;
constexpr std::int32_t kVTile = 32;
constexpr std::int32_t kInterTy = 8;
constexpr std::int32_t kMaxKSlots = 32; // Supports key_dim <= kMaxKSlots * kInterTy = 256.
constexpr float kL2Eps = 1.0e-6F;
constexpr float kSoftplusThreshold = 20.0F;
constexpr std::size_t kAlignBytes = 256;

bool add_aligned_span(std::size_t& offset, std::size_t count, std::size_t elem_size,
                      std::size_t& out_offset) noexcept {
    constexpr auto kMaxSize = std::numeric_limits<std::size_t>::max();
    if (elem_size == 0 || count > kMaxSize / elem_size)
        return false;
    const std::size_t bytes = count * elem_size;
    if (offset > kMaxSize - (kAlignBytes - 1))
        return false;
    const std::size_t aligned = (offset + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (bytes > kMaxSize - aligned)
        return false;
    out_offset = aligned;
    offset = aligned + bytes;
    return true;
}

struct WorkspaceLayout {
    std::size_t mixed_act_off{0};
    std::size_t q_off{0};
    std::size_t k_off{0};
    std::size_t g_off{0};
    std::size_t beta_off{0};
    std::size_t o_off{0};
    std::size_t a_off{0};
    std::size_t l_off{0};
    std::size_t w_off{0};
    std::size_t u_off{0};
    std::size_t total_bytes{0};
};

bool compute_layout(std::int64_t seq_len, std::int32_t num_key_heads, std::int32_t num_value_heads,
                    std::int32_t key_dim, std::int32_t value_dim, std::int32_t num_householder,
                    WorkspaceLayout& layout) noexcept {
    if (seq_len <= 0 || num_key_heads <= 0 || num_value_heads <= 0 ||
        num_value_heads % num_key_heads != 0 || key_dim <= 0 || key_dim > kMaxKSlots * kInterTy ||
        value_dim <= 0 || num_householder <= 0 || num_householder > 8)
        return false;

    const auto t = static_cast<std::size_t>(seq_len);
    const auto hk = static_cast<std::size_t>(num_key_heads);
    const auto hv = static_cast<std::size_t>(num_value_heads);
    const auto dk = static_cast<std::size_t>(key_dim);
    const auto dv = static_cast<std::size_t>(value_dim);
    const auto m = static_cast<std::size_t>(num_householder);
    const std::size_t v_width = hv * dv;
    const std::size_t k_width = hk * dk;
    const std::size_t conv_width = m * v_width + (m + 1) * k_width;
    const std::size_t t_virt = t * m;

    std::size_t off = 0;
    if (!add_aligned_span(off, t * conv_width, sizeof(__nv_bfloat16), layout.mixed_act_off))
        return false;
    if (!add_aligned_span(off, hk * t * dk, sizeof(float), layout.q_off))
        return false;
    if (!add_aligned_span(off, hk * t_virt * dk, sizeof(float), layout.k_off))
        return false;
    if (!add_aligned_span(off, hv * t_virt, sizeof(float), layout.g_off))
        return false;
    if (!add_aligned_span(off, hv * t_virt, sizeof(float), layout.beta_off))
        return false;
    if (!add_aligned_span(off, t * v_width, sizeof(float), layout.o_off))
        return false;

    if (seq_len > 1) {
        const std::size_t num_chunks = (t_virt + kChunkSize - 1) / kChunkSize;
        if (!add_aligned_span(off, hv * num_chunks * kChunkSize * kChunkSize, sizeof(float),
                              layout.a_off))
            return false;
        if (!add_aligned_span(off, hv * num_chunks * kChunkSize * kChunkSize, sizeof(float),
                              layout.l_off))
            return false;
        if (!add_aligned_span(off, hv * t_virt * dk, sizeof(float), layout.w_off))
            return false;
        if (!add_aligned_span(off, hv * t_virt * dv, sizeof(double), layout.u_off))
            return false;
    }

    if (off == 0)
        off = kAlignBytes;
    if (off > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        return false;
    layout.total_bytes = off;
    return true;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFU, val, offset));
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared_warps) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int num_warps = static_cast<int>((blockDim.x + 31) >> 5);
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
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int num_warps = static_cast<int>((blockDim.x + 31) >> 5);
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
    const float x = a_val + dt_bias;
    const float sp = x > kSoftplusThreshold ? x : log1pf(expf(x));
    return -expf(a_log) * sp;
}

__device__ __forceinline__ float compute_beta(float b_val) {
    const float sig = 1.0F / (1.0F + expf(-b_val));
    return __bfloat162float(__float2bfloat16_rn(sig));
}

__global__ void gdp_conv_silu_kernel(const __nv_bfloat16* __restrict__ mixed,
                                     const __nv_bfloat16* __restrict__ conv_state_in,
                                     const __nv_bfloat16* __restrict__ conv_w,
                                     __nv_bfloat16* __restrict__ mixed_act, std::int32_t seq_len,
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
                                    : mixed[static_cast<std::size_t>(r - hist) * conv_width + c];
        const __nv_bfloat16 w = conv_w[static_cast<std::size_t>(j) * conv_width + c];
        acc += __bfloat162float(x) * __bfloat162float(w);
    }
    const float act = acc / (1.0F + expf(-acc));
    mixed_act[static_cast<std::size_t>(t) * conv_width + c] = __float2bfloat16_rn(act);
}

__global__ void gdp_update_conv_state_kernel(const __nv_bfloat16* __restrict__ mixed,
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
                                       : mixed[static_cast<std::size_t>(r - hist) * conv_width + c];
    present_conv[static_cast<std::size_t>(j) * conv_width + c] = val;
}

__device__ __forceinline__ void l2_normalize_write(const __nv_bfloat16* src, float* dst,
                                                   std::int32_t dim, float post_scale,
                                                   float* s_warps) {
    float local_max = 0.0F;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < dim;
         d += static_cast<std::int32_t>(blockDim.x)) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[d])));
    }
    const float scale = fmaxf(block_reduce_max(local_max, s_warps), 1.0F);

    float local_sq = 0.0F;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < dim;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float xs = __bfloat162float(src[d]) / scale;
        local_sq += xs * xs;
    }
    const float root_eps = sqrtf(kL2Eps) / scale;
    const float inv_denom =
        rsqrtf(block_reduce_sum(local_sq, s_warps) + root_eps * root_eps) * post_scale;

    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < dim;
         d += static_cast<std::int32_t>(blockDim.x)) {
        dst[d] = (__bfloat162float(src[d]) / scale) * inv_denom;
    }
}

__global__ void gdp_prep_qk_kernel(const __nv_bfloat16* __restrict__ mixed_act,
                                   float* __restrict__ ws_q, float* __restrict__ ws_k,
                                   std::int32_t seq_len, std::int32_t num_key_heads,
                                   std::int32_t num_value_heads, std::int32_t key_dim,
                                   std::int32_t value_dim, std::int32_t num_householder) {
    const std::int32_t hk = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (hk >= num_key_heads || t >= seq_len)
        return;

    __shared__ float s_warps[8];
    const std::size_t v_width = static_cast<std::size_t>(num_value_heads) * value_dim;
    const std::size_t k_width = static_cast<std::size_t>(num_key_heads) * key_dim;
    const std::size_t m = static_cast<std::size_t>(num_householder);
    const std::size_t conv_width = m * v_width + (m + 1) * k_width;
    const std::size_t row_off = static_cast<std::size_t>(t) * conv_width;

    // Query lives at [m * v_width + m * k_width + hk * key_dim].
    const __nv_bfloat16* q_src =
        mixed_act + row_off + m * v_width + m * k_width + static_cast<std::size_t>(hk) * key_dim;
    float* q_dst = ws_q + (static_cast<std::size_t>(hk) * seq_len + t) * key_dim;
    l2_normalize_write(q_src, q_dst, key_dim, rsqrtf(static_cast<float>(key_dim)), s_warps);

    // Keys for each Householder sub-step s in [0, m).
    const std::size_t t_virt = static_cast<std::size_t>(seq_len) * m;
    for (std::size_t s = 0; s < m; ++s) {
        const __nv_bfloat16* k_src = mixed_act + row_off + m * v_width + s * k_width +
                                     static_cast<std::size_t>(hk) * key_dim;
        float* k_dst =
            ws_k +
            (static_cast<std::size_t>(hk) * t_virt + static_cast<std::size_t>(t) * m + s) * key_dim;
        l2_normalize_write(k_src, k_dst, key_dim, 1.0F, s_warps);
    }
}

__global__ void gdp_prep_gates_kernel(const __nv_bfloat16* __restrict__ a_raw,
                                      const __nv_bfloat16* __restrict__ b_raw,
                                      const float* __restrict__ a_log,
                                      const float* __restrict__ dt_bias, float* __restrict__ ws_g,
                                      float* __restrict__ ws_beta, std::int32_t seq_len,
                                      std::int32_t num_value_heads, std::int32_t num_householder) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(seq_len) * num_value_heads;
    if (idx >= total)
        return;

    const std::size_t t = idx / static_cast<std::size_t>(num_value_heads);
    const std::size_t hv = idx % static_cast<std::size_t>(num_value_heads);
    const std::size_t m = static_cast<std::size_t>(num_householder);
    const std::size_t t_virt = static_cast<std::size_t>(seq_len) * m;

    const float g = compute_log_decay(__bfloat162float(a_raw[idx]), dt_bias[hv], a_log[hv]);
    const std::size_t dst_base = hv * t_virt + t * m;
    ws_g[dst_base] = g;
    for (std::size_t s = 1; s < m; ++s)
        ws_g[dst_base + s] = 0.0F;

    for (std::size_t s = 0; s < m; ++s) {
        const std::size_t b_idx = (t * m + s) * static_cast<std::size_t>(num_value_heads) + hv;
        ws_beta[dst_base + s] = compute_beta(__bfloat162float(b_raw[b_idx]));
    }
}

__global__ void
gdp_decode_step_kernel(const __nv_bfloat16* __restrict__ mixed_act, const float* __restrict__ ws_q,
                       const float* __restrict__ ws_k, const float* __restrict__ ws_g,
                       const float* __restrict__ ws_beta, const float* __restrict__ state_in,
                       float* __restrict__ ws_o, float* __restrict__ present_state,
                       std::int32_t num_key_heads, std::int32_t num_value_heads,
                       std::int32_t key_dim, std::int32_t value_dim, std::int32_t num_householder) {
    const std::int32_t hv = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.y) * kVTile + threadIdx.x;
    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    if (hv >= num_value_heads)
        return;

    __shared__ double s_red[kInterTy][kVTile];

    const std::int32_t groups = num_value_heads / num_key_heads;
    const std::int32_t hk = hv / groups;
    const std::size_t m = static_cast<std::size_t>(num_householder);
    const std::size_t v_width = static_cast<std::size_t>(num_value_heads) * value_dim;
    const std::size_t state_head_off = static_cast<std::size_t>(hv) * key_dim * value_dim;

    const double decay = exp(static_cast<double>(ws_g[static_cast<std::size_t>(hv) * m]));
    float s_reg[kMaxKSlots];
    std::int32_t num_slots = 0;
    if (v < value_dim) {
        for (std::int32_t k = ty; k < key_dim; k += kInterTy) {
            const double val =
                static_cast<double>(
                    state_in[state_head_off + static_cast<std::size_t>(k) * value_dim + v]) *
                decay;
            s_reg[num_slots++] = static_cast<float>(val);
        }
    }

    for (std::size_t s = 0; s < m; ++s) {
        const float* k_ptr = ws_k + (static_cast<std::size_t>(hk) * m + s) * key_dim;
        double ks_part = 0.0;
        if (v < value_dim) {
            std::int32_t slot = 0;
            for (std::int32_t k = ty; k < key_dim; k += kInterTy)
                ks_part += static_cast<double>(k_ptr[k]) * static_cast<double>(s_reg[slot++]);
        }
        s_red[ty][tx] = ks_part;
        __syncthreads();

        double upd = 0.0;
        if (v < value_dim) {
            double ks = 0.0;
            for (std::int32_t i = 0; i < kInterTy; ++i)
                ks += s_red[i][tx];
            const std::size_t v_idx = s * v_width + static_cast<std::size_t>(hv) * value_dim +
                                      static_cast<std::size_t>(v);
            const double v_val = static_cast<double>(__bfloat162float(mixed_act[v_idx]));
            const double beta = static_cast<double>(ws_beta[static_cast<std::size_t>(hv) * m + s]);
            upd = beta * (v_val - ks);
        }
        __syncthreads();

        if (v < value_dim) {
            std::int32_t slot = 0;
            for (std::int32_t k = ty; k < key_dim; k += kInterTy) {
                const double s_new =
                    static_cast<double>(s_reg[slot]) + static_cast<double>(k_ptr[k]) * upd;
                s_reg[slot++] = static_cast<float>(s_new);
            }
        }
    }

    const float* q_ptr = ws_q + static_cast<std::size_t>(hk) * key_dim;
    double o_part = 0.0;
    if (v < value_dim) {
        std::int32_t slot = 0;
        for (std::int32_t k = ty; k < key_dim; k += kInterTy) {
            const float s_val = s_reg[slot++];
            present_state[state_head_off + static_cast<std::size_t>(k) * value_dim + v] = s_val;
            o_part += static_cast<double>(q_ptr[k]) * static_cast<double>(s_val);
        }
    }
    s_red[ty][tx] = o_part;
    __syncthreads();

    if (ty == 0 && v < value_dim) {
        double o_val = 0.0;
        for (std::int32_t i = 0; i < kInterTy; ++i)
            o_val += s_red[i][tx];
        ws_o[static_cast<std::size_t>(hv) * value_dim + v] =
            __bfloat162float(__float2bfloat16_rn(static_cast<float>(o_val)));
    }
}

__global__ void gdp_chunk_wy_kernel(const float* __restrict__ ws_q, const float* __restrict__ ws_k,
                                    const float* __restrict__ ws_g,
                                    const float* __restrict__ ws_beta, float* __restrict__ ws_a,
                                    float* __restrict__ ws_l, float* __restrict__ ws_w,
                                    std::int32_t seq_len, std::int32_t num_key_heads,
                                    std::int32_t num_value_heads, std::int32_t key_dim,
                                    std::int32_t num_householder) {
    const std::int32_t hv = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t t_virt = seq_len * num_householder;
    const std::int32_t t0 = c * kChunkSize;
    const std::int32_t clen = min(kChunkSize, t_virt - t0);
    if (hv >= num_value_heads || clen <= 0)
        return;

    __shared__ float s_g[kChunkSize];
    __shared__ float s_exp_pref[kChunkSize];
    __shared__ float s_beta[kChunkSize];
    __shared__ float s_m[kChunkSize][kChunkSize];
    __shared__ float s_a[kChunkSize][kChunkSize];

    const std::int32_t groups = num_value_heads / num_key_heads;
    const std::int32_t hk = hv / groups;
    const std::size_t hv_off = static_cast<std::size_t>(hv) * t_virt;
    const std::size_t hk_off = static_cast<std::size_t>(hk) * t_virt;
    const std::size_t hkq_off = static_cast<std::size_t>(hk) * seq_len;

    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (std::int32_t i = 0; i < clen; ++i) {
            const float gi = ws_g[hv_off + t0 + i];
            s_g[i] = gi;
            sum += static_cast<double>(gi);
            s_exp_pref[i] = static_cast<float>(exp(sum));
            s_beta[i] = ws_beta[hv_off + t0 + i];
        }
    }
    __syncthreads();

    const std::size_t num_chunks = static_cast<std::size_t>((t_virt + kChunkSize - 1) / kChunkSize);
    const std::size_t mat_base =
        (static_cast<std::size_t>(hv) * num_chunks + c) * kChunkSize * kChunkSize;
    float* l_dst = ws_l + mat_base;
    float* a_dst = ws_a + mat_base;

    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < kChunkSize * kChunkSize;
         idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t i = idx / kChunkSize;
        const std::int32_t j = idx % kChunkSize;
        float m_val = 0.0F;
        float l_val = 0.0F;
        if (i < clen && j <= i) {
            const std::int32_t sv_i = t0 + i;
            const bool is_read = (sv_i % num_householder) == (num_householder - 1);
            const float* ki = ws_k + (hk_off + sv_i) * key_dim;
            const float* kj = ws_k + (hk_off + t0 + j) * key_dim;
            const float* qi =
                is_read ? (ws_q + (hkq_off + sv_i / num_householder) * key_dim) : nullptr;

            double g_interval = 0.0;
            for (std::int32_t r = j + 1; r <= i; ++r)
                g_interval += static_cast<double>(s_g[r]);
            const float decay = static_cast<float>(exp(g_interval));

            float qk = 0.0F;
            float kk = 0.0F;
            for (std::int32_t d = 0; d < key_dim; ++d) {
                const float kjd = kj[d];
                if (is_read)
                    qk += qi[d] * kjd;
                if (j < i)
                    kk += ki[d] * kjd;
            }
            if (is_read)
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

    const std::int32_t total_ik = clen * key_dim;
    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < total_ik;
         idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t i = idx / key_dim;
        const std::int32_t d = idx % key_dim;
        float acc = 0.0F;
        for (std::int32_t j = 0; j <= i; ++j) {
            const float scale = s_beta[j] * s_exp_pref[j];
            acc += s_a[i][j] * scale * ws_k[(hk_off + t0 + j) * key_dim + d];
        }
        ws_w[(hv_off + t0 + i) * key_dim + d] = acc;
    }
}

__global__ void gdp_compute_u_raw_kernel(const __nv_bfloat16* __restrict__ mixed_act,
                                         const float* __restrict__ ws_a,
                                         const float* __restrict__ ws_beta,
                                         double* __restrict__ ws_u, std::int32_t seq_len,
                                         std::int32_t num_key_heads, std::int32_t num_value_heads,
                                         std::int32_t key_dim, std::int32_t value_dim,
                                         std::int32_t num_householder) {
    const std::int32_t hv = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.z) * kVTile + threadIdx.x;
    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    const std::int32_t t_virt = seq_len * num_householder;
    const std::int32_t t0 = c * kChunkSize;
    const std::int32_t clen = min(kChunkSize, t_virt - t0);
    if (hv >= num_value_heads || clen <= 0)
        return;

    __shared__ float s_a[kChunkSize][kChunkSize];
    __shared__ double s_bv[kChunkSize][kVTile];

    const std::size_t num_chunks = static_cast<std::size_t>((t_virt + kChunkSize - 1) / kChunkSize);
    const float* a_src =
        ws_a + (static_cast<std::size_t>(hv) * num_chunks + c) * kChunkSize * kChunkSize;
    const std::int32_t tid = ty * kVTile + tx;
    for (std::int32_t idx = tid; idx < kChunkSize * kChunkSize; idx += kVTile * kInterTy)
        s_a[idx / kChunkSize][idx % kChunkSize] = a_src[idx];

    const std::size_t m = static_cast<std::size_t>(num_householder);
    const std::size_t v_width = static_cast<std::size_t>(num_value_heads) * value_dim;
    const std::size_t k_width = static_cast<std::size_t>(num_key_heads) * key_dim;
    const std::size_t conv_width = m * v_width + (m + 1) * k_width;
    const std::size_t hv_off = static_cast<std::size_t>(hv) * t_virt;

    for (std::int32_t j = ty; j < clen; j += kInterTy) {
        double val = 0.0;
        if (v < value_dim) {
            const std::int32_t sv = t0 + j;
            const std::size_t real_t = static_cast<std::size_t>(sv / num_householder);
            const std::size_t sub = static_cast<std::size_t>(sv % num_householder);
            const std::size_t v_idx = real_t * conv_width + sub * v_width +
                                      static_cast<std::size_t>(hv) * value_dim +
                                      static_cast<std::size_t>(v);
            const double vj = static_cast<double>(__bfloat162float(mixed_act[v_idx]));
            val = static_cast<double>(ws_beta[hv_off + sv]) * vj;
        }
        s_bv[j][tx] = val;
    }
    __syncthreads();

    if (v < value_dim) {
        for (std::int32_t i = ty; i < clen; i += kInterTy) {
            double acc = 0.0;
            for (std::int32_t j = 0; j <= i; ++j)
                acc += static_cast<double>(s_a[i][j]) * s_bv[j][tx];
            ws_u[(hv_off + t0 + i) * value_dim + v] = acc;
        }
    }
}

__global__ void gdp_inter_chunk_kernel(
    const float* __restrict__ ws_q, const float* __restrict__ ws_k, const float* __restrict__ ws_w,
    const double* __restrict__ ws_u, const float* __restrict__ ws_g, const float* __restrict__ ws_l,
    const float* __restrict__ state_in, float* __restrict__ ws_o, float* __restrict__ present_state,
    std::int32_t seq_len, std::int32_t num_key_heads, std::int32_t num_value_heads,
    std::int32_t key_dim, std::int32_t value_dim, std::int32_t num_householder) {
    const std::int32_t hv = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.y) * kVTile + threadIdx.x;
    const std::int32_t tx = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty = static_cast<std::int32_t>(threadIdx.y);
    if (hv >= num_value_heads)
        return;

    __shared__ float s_g[kChunkSize];
    __shared__ float s_exp_pref[kChunkSize];
    __shared__ float s_exp_rem[kChunkSize];
    __shared__ double s_u[kChunkSize][kVTile];
    __shared__ double s_red[kInterTy][kVTile];

    const std::int32_t groups = num_value_heads / num_key_heads;
    const std::int32_t hk = hv / groups;
    const std::int32_t t_virt = seq_len * num_householder;
    const std::int32_t num_chunks = (t_virt + kChunkSize - 1) / kChunkSize;
    const std::size_t hv_off = static_cast<std::size_t>(hv) * t_virt;
    const std::size_t hk_off = static_cast<std::size_t>(hk) * t_virt;
    const std::size_t hkq_off = static_cast<std::size_t>(hk) * seq_len;
    const std::size_t state_head_off = static_cast<std::size_t>(hv) * key_dim * value_dim;
    const std::size_t v_width = static_cast<std::size_t>(num_value_heads) * value_dim;

    float s_reg[kMaxKSlots];
    if (v < value_dim) {
        std::int32_t slot = 0;
        for (std::int32_t k = ty; k < key_dim; k += kInterTy)
            s_reg[slot++] = state_in[state_head_off + static_cast<std::size_t>(k) * value_dim + v];
    }

    for (std::int32_t c = 0; c < num_chunks; ++c) {
        const std::int32_t t0 = c * kChunkSize;
        const std::int32_t clen = min(kChunkSize, t_virt - t0);
        if (tx == 0 && ty == 0) {
            double pref = 0.0;
            for (std::int32_t i = 0; i < clen; ++i) {
                const float gi = ws_g[hv_off + t0 + i];
                s_g[i] = gi;
                pref += static_cast<double>(gi);
                s_exp_pref[i] = static_cast<float>(exp(pref));
            }
            double rem = 0.0;
            for (std::int32_t j = clen - 1; j >= 0; --j) {
                s_exp_rem[j] = static_cast<float>(exp(rem));
                rem += static_cast<double>(s_g[j]);
            }
        }
        __syncthreads();

        // Corrected U[i] = U_raw[i] - W[i]^T S_prev.
        for (std::int32_t i = 0; i < clen; ++i) {
            const float* wi = ws_w + (hv_off + t0 + i) * key_dim;
            double part = 0.0;
            if (v < value_dim) {
                std::int32_t slot = 0;
                for (std::int32_t k = ty; k < key_dim; k += kInterTy)
                    part += static_cast<double>(wi[k]) * static_cast<double>(s_reg[slot++]);
            }
            s_red[ty][tx] = part;
            __syncthreads();
            if (ty == 0) {
                double ws = 0.0;
                for (std::int32_t r = 0; r < kInterTy; ++r)
                    ws += s_red[r][tx];
                s_u[i][tx] = v < value_dim ? (ws_u[(hv_off + t0 + i) * value_dim + v] - ws) : 0.0;
            }
            __syncthreads();
        }

        // Real token outputs at every step (t0 + i) % num_householder == num_householder - 1.
        const float* l_mat =
            ws_l + (static_cast<std::size_t>(hv) * num_chunks + c) * kChunkSize * kChunkSize;
        for (std::int32_t i = 0; i < clen; ++i) {
            const std::int32_t sv = t0 + i;
            if (sv % num_householder != num_householder - 1)
                continue;
            const std::int32_t real_t = sv / num_householder;
            const float* qi = ws_q + (hkq_off + real_t) * key_dim;
            double part = 0.0;
            if (v < value_dim) {
                std::int32_t slot = 0;
                for (std::int32_t k = ty; k < key_dim; k += kInterTy)
                    part += static_cast<double>(qi[k]) * static_cast<double>(s_reg[slot++]);
            }
            s_red[ty][tx] = part;
            __syncthreads();
            if (ty == 0 && v < value_dim) {
                double qs = 0.0;
                for (std::int32_t r = 0; r < kInterTy; ++r)
                    qs += s_red[r][tx];
                double o = static_cast<double>(s_exp_pref[i]) * qs;
                const float* l_row = l_mat + i * kChunkSize;
                for (std::int32_t j = 0; j <= i; ++j)
                    o += static_cast<double>(l_row[j]) * s_u[j][tx];
                ws_o[static_cast<std::size_t>(real_t) * v_width +
                     static_cast<std::size_t>(hv) * value_dim + v] =
                    __bfloat162float(__float2bfloat16_rn(static_cast<float>(o)));
            }
            __syncthreads();
        }

        // State update across the chunk.
        const double chunk_decay = static_cast<double>(s_exp_pref[clen - 1]);
        if (v < value_dim) {
            std::int32_t slot = 0;
            for (std::int32_t k = ty; k < key_dim; k += kInterTy) {
                double acc = static_cast<double>(s_reg[slot]) * chunk_decay;
                for (std::int32_t j = 0; j < clen; ++j) {
                    const double kj = static_cast<double>(ws_k[(hk_off + t0 + j) * key_dim + k]);
                    acc += static_cast<double>(s_exp_rem[j]) * kj * s_u[j][tx];
                }
                s_reg[slot++] = static_cast<float>(acc);
            }
        }
        __syncthreads();
    }

    if (v < value_dim) {
        std::int32_t slot = 0;
        for (std::int32_t k = ty; k < key_dim; k += kInterTy)
            present_state[state_head_off + static_cast<std::size_t>(k) * value_dim + v] =
                s_reg[slot++];
    }
}

__global__ void gdp_gated_group_rms_norm_kernel(const float* __restrict__ ws_o,
                                                const __nv_bfloat16* __restrict__ gate,
                                                const float* __restrict__ norm_w,
                                                __nv_bfloat16* __restrict__ out,
                                                std::int32_t seq_len, std::int32_t num_key_heads,
                                                std::int32_t value_width, float norm_eps) {
    const std::int32_t hk = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    if (hk >= num_key_heads || t >= seq_len)
        return;

    __shared__ float s_warps[8];
    const std::int32_t group_size = value_width / num_key_heads;
    const std::size_t g_off = static_cast<std::size_t>(hk) * group_size;
    const std::size_t row_off = static_cast<std::size_t>(t) * value_width + g_off;

    // Gate first: y = x * silu(gate), then RMSNorm over the group, then multiply by weight.
    float local_max = 0.0F;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < group_size;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float gv = __bfloat162float(gate[row_off + d]);
        const float y = ws_o[row_off + d] * (gv / (1.0F + expf(-gv)));
        local_max = fmaxf(local_max, fabsf(y));
    }
    const float scale = fmaxf(block_reduce_max(local_max, s_warps), 1.0F);

    float local_sq = 0.0F;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < group_size;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float gv = __bfloat162float(gate[row_off + d]);
        const float y = ws_o[row_off + d] * (gv / (1.0F + expf(-gv)));
        const float ys = y / scale;
        local_sq += ys * ys;
    }
    const float mean_sq = block_reduce_sum(local_sq, s_warps) / static_cast<float>(group_size);
    const float root_eps = sqrtf(norm_eps) / scale;
    const float inv_rms = rsqrtf(mean_sq + root_eps * root_eps) / scale;

    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < group_size;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float gv = __bfloat162float(gate[row_off + d]);
        const float y = ws_o[row_off + d] * (gv / (1.0F + expf(-gv)));
        out[row_off + d] = __float2bfloat16_rn(y * inv_rms * norm_w[g_off + d]);
    }
}

} // namespace

std::int64_t gdp_workspace_bytes(std::int64_t max_tokens, std::int32_t num_key_heads,
                                 std::int32_t num_value_heads, std::int32_t key_dim,
                                 std::int32_t value_dim, std::int32_t num_householder) noexcept {
    WorkspaceLayout layout{};
    if (!compute_layout(max_tokens, num_key_heads, num_value_heads, key_dim, value_dim,
                        num_householder, layout))
        return -1;
    return static_cast<std::int64_t>(layout.total_bytes);
}

cudaError_t launch_gdp_forward(const GdpForwardParams& params, cudaStream_t stream) noexcept {
    WorkspaceLayout layout{};
    if (!compute_layout(params.seq_len, params.num_key_heads, params.num_value_heads,
                        params.key_dim, params.value_dim, params.num_householder, layout))
        return cudaErrorInvalidValue;
    if (params.workspace == nullptr || params.workspace_bytes < layout.total_bytes)
        return cudaErrorInvalidValue;
    if (params.kernel_size < 2 || params.kernel_size > 8)
        return cudaErrorInvalidValue;

    auto* base = static_cast<unsigned char*>(params.workspace);
    auto* mixed_act = reinterpret_cast<__nv_bfloat16*>(base + layout.mixed_act_off);
    auto* ws_q = reinterpret_cast<float*>(base + layout.q_off);
    auto* ws_k = reinterpret_cast<float*>(base + layout.k_off);
    auto* ws_g = reinterpret_cast<float*>(base + layout.g_off);
    auto* ws_beta = reinterpret_cast<float*>(base + layout.beta_off);
    auto* ws_o = reinterpret_cast<float*>(base + layout.o_off);

    const auto* mixed_bf16 = static_cast<const __nv_bfloat16*>(params.mixed);
    const auto* gate_bf16 = static_cast<const __nv_bfloat16*>(params.gate);
    const auto* a_raw_bf16 = static_cast<const __nv_bfloat16*>(params.a_raw);
    const auto* b_raw_bf16 = static_cast<const __nv_bfloat16*>(params.b_raw);
    const auto* conv_in_bf16 = static_cast<const __nv_bfloat16*>(params.conv_state_in);
    const auto* conv_w_bf16 = static_cast<const __nv_bfloat16*>(params.conv_w);
    auto* out_bf16 = static_cast<__nv_bfloat16*>(params.out);
    auto* present_conv_bf16 = static_cast<__nv_bfloat16*>(params.present_conv);

    const std::int32_t value_width = params.num_value_heads * params.value_dim;
    const std::int32_t key_width = params.num_key_heads * params.key_dim;
    const std::int32_t conv_width =
        params.num_householder * value_width + (params.num_householder + 1) * key_width;

    const dim3 conv_block(256);
    const dim3 conv_grid(static_cast<unsigned>((conv_width + 255) / 256),
                         static_cast<unsigned>(params.seq_len));
    gdp_conv_silu_kernel<<<conv_grid, conv_block, 0, stream>>>(
        mixed_bf16, conv_in_bf16, conv_w_bf16, mixed_act, params.seq_len, conv_width,
        params.kernel_size);

    const dim3 conv_state_grid(static_cast<unsigned>((conv_width + 255) / 256),
                               static_cast<unsigned>(params.kernel_size - 1));
    gdp_update_conv_state_kernel<<<conv_state_grid, conv_block, 0, stream>>>(
        mixed_bf16, conv_in_bf16, present_conv_bf16, params.seq_len, conv_width,
        params.kernel_size);

    const dim3 qk_grid(static_cast<unsigned>(params.num_key_heads),
                       static_cast<unsigned>(params.seq_len));
    gdp_prep_qk_kernel<<<qk_grid, 128, 0, stream>>>(
        mixed_act, ws_q, ws_k, params.seq_len, params.num_key_heads, params.num_value_heads,
        params.key_dim, params.value_dim, params.num_householder);

    const std::size_t gate_total =
        static_cast<std::size_t>(params.seq_len) * params.num_value_heads;
    const unsigned gate_blocks = static_cast<unsigned>((gate_total + 255) / 256);
    gdp_prep_gates_kernel<<<gate_blocks, 256, 0, stream>>>(
        a_raw_bf16, b_raw_bf16, params.a_log, params.dt_bias, ws_g, ws_beta, params.seq_len,
        params.num_value_heads, params.num_householder);

    const std::int32_t v_blocks = (params.value_dim + kVTile - 1) / kVTile;
    const dim3 inter_block(kVTile, kInterTy);
    if (params.seq_len == 1) {
        const dim3 dec_grid(static_cast<unsigned>(params.num_value_heads),
                            static_cast<unsigned>(v_blocks));
        gdp_decode_step_kernel<<<dec_grid, inter_block, 0, stream>>>(
            mixed_act, ws_q, ws_k, ws_g, ws_beta, params.state_in, ws_o, params.present_state,
            params.num_key_heads, params.num_value_heads, params.key_dim, params.value_dim,
            params.num_householder);
    } else {
        auto* ws_a = reinterpret_cast<float*>(base + layout.a_off);
        auto* ws_l = reinterpret_cast<float*>(base + layout.l_off);
        auto* ws_w = reinterpret_cast<float*>(base + layout.w_off);
        auto* ws_u = reinterpret_cast<double*>(base + layout.u_off);
        const std::int32_t t_virt = params.seq_len * params.num_householder;
        const std::int32_t num_chunks = (t_virt + kChunkSize - 1) / kChunkSize;

        const dim3 wy_grid(static_cast<unsigned>(params.num_value_heads),
                           static_cast<unsigned>(num_chunks));
        gdp_chunk_wy_kernel<<<wy_grid, 256, 0, stream>>>(
            ws_q, ws_k, ws_g, ws_beta, ws_a, ws_l, ws_w, params.seq_len, params.num_key_heads,
            params.num_value_heads, params.key_dim, params.num_householder);

        const dim3 u_grid(static_cast<unsigned>(params.num_value_heads),
                          static_cast<unsigned>(num_chunks), static_cast<unsigned>(v_blocks));
        gdp_compute_u_raw_kernel<<<u_grid, inter_block, 0, stream>>>(
            mixed_act, ws_a, ws_beta, ws_u, params.seq_len, params.num_key_heads,
            params.num_value_heads, params.key_dim, params.value_dim, params.num_householder);

        const dim3 inter_grid(static_cast<unsigned>(params.num_value_heads),
                              static_cast<unsigned>(v_blocks));
        gdp_inter_chunk_kernel<<<inter_grid, inter_block, 0, stream>>>(
            ws_q, ws_k, ws_w, ws_u, ws_g, ws_l, params.state_in, ws_o, params.present_state,
            params.seq_len, params.num_key_heads, params.num_value_heads, params.key_dim,
            params.value_dim, params.num_householder);
    }

    const dim3 norm_grid(static_cast<unsigned>(params.num_key_heads),
                         static_cast<unsigned>(params.seq_len));
    gdp_gated_group_rms_norm_kernel<<<norm_grid, 256, 0, stream>>>(
        ws_o, gate_bf16, params.norm_w, out_bf16, params.seq_len, params.num_key_heads, value_width,
        params.norm_eps);

    return cudaGetLastError();
}

} // namespace trtmc::dory2
