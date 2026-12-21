/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace trtmc::qwen4_moe {

enum class GdnGateType : std::int32_t {
    kSilu = 0,
    kSigmoid = 1,
};

struct GdnForwardParams {
    const std::uint16_t* qkv{nullptr};     // [T, conv_dim] BF16
    const float* z{nullptr};               // [T, val_total] FP32
    const float* a_proj{nullptr};          // [T, v_heads] FP32
    const float* b_raw{nullptr};           // [T, v_heads] FP32
    const std::uint16_t* history{nullptr}; // [hist_len, conv_dim] BF16
    const float* conv_w{nullptr};          // [conv_dim, kernel_size] FP32
    const float* neg_exp_a{nullptr};       // [v_heads] FP32
    const float* dt_bias{nullptr};         // [v_heads] FP32
    const float* norm_w{nullptr};          // [v_dim] FP32
    const float* state{nullptr};           // [v_heads, k_dim, v_dim] FP32
    std::uint16_t* out{nullptr};           // [T, val_total] BF16
    std::uint16_t* new_history{nullptr};   // [hist_len, conv_dim] BF16
    float* new_state{nullptr};             // [v_heads, k_dim, v_dim] FP32
    std::int32_t seq_len{0};
    std::int32_t k_heads{0};
    std::int32_t v_heads{0};
    std::int32_t k_dim{0};
    std::int32_t v_dim{0};
    std::int32_t kernel_size{0};
    GdnGateType gate_type{GdnGateType::kSigmoid};
    float eps{1e-6F};
};

cudaError_t launch_gdn_forward(const GdnForwardParams& params, cudaStream_t stream) noexcept;

using TvmFfiGetStreamFn = void* (*)(std::int32_t, std::int32_t);
using TvmFfiSetErrorFn = void (*)(const char*, const char*);
void bind_tvm_ffi_env(TvmFfiGetStreamFn get_stream, TvmFfiSetErrorFn set_error) noexcept;

void initialize_gdn_kernels(const char* bridge_path = nullptr);

} // namespace trtmc::qwen4_moe

extern "C" {
int trtmc_qwen4_moe_has_gdn_kernels() noexcept;
const char* trtmc_qwen4_moe_initialize_gdn_kernels() noexcept;
const char* trtmc_qwen4_moe_initialize_gdn_kernels_from_bridge(const char* bridge_path) noexcept;
}
