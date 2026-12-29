/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace trtmc::dory2 {

struct GdpForwardParams {
    const void* mixed;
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
    std::int32_t num_key_heads;
    std::int32_t num_value_heads;
    std::int32_t key_dim;
    std::int32_t value_dim;
    std::int32_t kernel_size;
    std::int32_t num_householder;
    float norm_eps;
};

std::int64_t gdp_workspace_bytes(std::int64_t max_tokens, std::int32_t num_key_heads,
                                 std::int32_t num_value_heads, std::int32_t key_dim,
                                 std::int32_t value_dim, std::int32_t num_householder) noexcept;

cudaError_t launch_gdp_forward(const GdpForwardParams& params, cudaStream_t stream) noexcept;

void initialize_gdp_kernels(const char* bridge_path = nullptr);

} // namespace trtmc::dory2

extern "C" {
int trtmc_dory2_has_gdp_kernels() noexcept;
const char* trtmc_dory2_initialize_gdp_kernels() noexcept;
const char* trtmc_dory2_initialize_gdp_kernels_from_bridge(const char* bridge_path) noexcept;
std::int64_t trtmc_dory2_gdp_workspace_bytes(std::int64_t max_tokens, std::int32_t num_key_heads,
                                             std::int32_t num_value_heads, std::int32_t key_dim,
                                             std::int32_t value_dim,
                                             std::int32_t num_householder) noexcept;
}
