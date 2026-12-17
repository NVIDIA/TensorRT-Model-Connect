/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace trtmc::olmo_hybrid {

struct GdnForwardParams {
    const void* qkv;
    const void* gate;
    const void* a_raw;
    const void* b_raw;
    const void* conv_state_in;
    const void* conv_w;
    const float* a_log;
    const float* dt_bias;
    const float* norm_w;
    const float* state_in;
    void* workspace;
    std::size_t workspace_bytes;
    void* out;
    void* present_conv;
    float* present_state;
    std::int32_t seq_len;
    std::int32_t num_heads;
    std::int32_t key_dim;
    std::int32_t value_dim;
    std::int32_t kernel_size;
    bool scale_beta;
    float norm_eps;
};

std::int64_t gdn_workspace_bytes(std::int64_t max_tokens, std::int32_t num_heads,
                                 std::int32_t key_dim, std::int32_t value_dim) noexcept;

cudaError_t launch_gdn_forward(const GdnForwardParams& params, cudaStream_t stream) noexcept;

void initialize_gdn_kernels(const char* bridge_path = nullptr);

} // namespace trtmc::olmo_hybrid

extern "C" {
int trtmc_olmo_hybrid_has_gdn_kernels() noexcept;
const char* trtmc_olmo_hybrid_initialize_gdn_kernels() noexcept;
const char* trtmc_olmo_hybrid_initialize_gdn_kernels_from_bridge(const char* bridge_path) noexcept;
std::int64_t trtmc_olmo_hybrid_gdn_workspace_bytes(std::int64_t max_tokens, std::int32_t num_heads,
                                                   std::int32_t key_dim,
                                                   std::int32_t value_dim) noexcept;
}
