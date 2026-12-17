/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace trtmc::qwen3_5_moe {

enum class GdnActDType : int {
    kFloat32 = 0,
    kFloat16 = 1,
    kBFloat16 = 2,
};

enum class GdnGateType : int {
    kSilu = 0,
    kSigmoid = 1,
};

struct GdnForwardParams {
    const void* qkv;
    const void* z;
    const void* a_raw;
    const void* b_raw;
    const void* conv_state_in;
    const void* conv_w;
    const void* conv_bias;
    const float* A;
    const float* dt_bias;
    const float* norm_w;
    const float* ssm_state_in;
    void* workspace;
    std::size_t workspace_bytes;
    void* out;
    void* present_conv;
    float* present_ssm;
    int32_t seq_len;
    int32_t conv_dim;
    int32_t d_conv;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    GdnActDType act_dtype;
    GdnGateType gate_type;
    float eps;
};

// Required workspace bytes for any dynamic sequence length 1..max_tokens.
// Returns -1 on invalid dimensions or overflow.
std::int64_t gdn_workspace_bytes(std::int64_t max_tokens, std::int32_t conv_dim,
                                 std::int32_t num_heads, std::int32_t head_dim) noexcept;

cudaError_t launch_gdn_forward(const GdnForwardParams& params, cudaStream_t stream);

using TvmFfiGetStreamFn = void* (*)(std::int32_t, std::int32_t);
using TvmFfiSetErrorFn = void (*)(const char*, const char*);

// Bind TVM-FFI C runtime helpers resolved from the loaded BYOK bridge so the family
// library does not require a direct DT_NEEDED link against libtvm_ffi.so.
void bind_tvm_ffi_env(TvmFfiGetStreamFn get_stream, TvmFfiSetErrorFn set_error) noexcept;

// Register the TVM-FFI BYOK GDN kernel for TensorRT build and runtime use.
void initialize_gdn_kernels(const char* bridge_path = nullptr);

} // namespace trtmc::qwen3_5_moe

extern "C" {
const char* trtmc_qwen3_5_moe_initialize_gdn_kernels() noexcept;
const char* trtmc_qwen3_5_moe_initialize_gdn_kernels_from_bridge(const char* bridge_path) noexcept;
int32_t trtmc_qwen3_5_moe_has_gdn_kernels() noexcept;
std::int64_t trtmc_qwen3_5_moe_gdn_workspace_bytes(std::int64_t max_tokens, std::int32_t conv_dim,
                                                   std::int32_t num_heads,
                                                   std::int32_t head_dim) noexcept;
}
