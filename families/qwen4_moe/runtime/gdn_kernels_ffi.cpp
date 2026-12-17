/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen4_moe/runtime/gdn_kernels.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {

using Tensor = tvm::ffi::TensorView;
using trtmc::qwen4_moe::GdnForwardParams;
using trtmc::qwen4_moe::GdnGateType;

void* tensor_ptr(Tensor value) {
    const auto address = reinterpret_cast<std::uintptr_t>(value.data_ptr());
    if (!address || value.byte_offset() > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor has an invalid data pointer");
    return reinterpret_cast<void*>(address + value.byte_offset());
}

std::size_t tensor_bytes(Tensor value) {
    if (value.ndim() < 1 || value.ndim() > 8)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor rank is out of range");
    std::size_t elements = 1;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    for (int axis = 0; axis < value.ndim(); ++axis) {
        const auto dim = value.shape()[axis];
        if (dim <= 0 || static_cast<std::size_t>(dim) > max_size / elements)
            throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor has invalid shape");
        elements *= static_cast<std::size_t>(dim);
    }
    const std::size_t itemsize = static_cast<std::size_t>(value.dtype().bits / 8);
    if (itemsize == 0 || elements > max_size / itemsize)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor byte size overflows");
    return elements * itemsize;
}

void validate_cuda_tensor(Tensor value, int device, std::size_t alignment) {
    tensor_bytes(value);
    if (value.device().device_type != kDLCUDA || value.device().device_id != device ||
        value.dtype().lanes != 1 || !value.IsContiguous() ||
        reinterpret_cast<std::uintptr_t>(tensor_ptr(value)) % alignment != 0U)
        throw std::invalid_argument(
            "Qwen4-MoE BYOK GDN requires aligned contiguous tensors on one CUDA device");
}

void validate_bf16_tensor(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLBfloat || dtype.bits != 16 || dtype.lanes != 1)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN expects bfloat16 tensor");
    validate_cuda_tensor(value, device, sizeof(std::uint16_t));
}

void validate_fp32_tensor(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN expects float32 tensor");
    validate_cuda_tensor(value, device, alignof(float));
}

void require_separate(Tensor a, Tensor b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(a));
    const auto b_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(b));
    const auto a_bytes = tensor_bytes(a);
    const auto b_bytes = tensor_bytes(b);
    if (a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN output storage overlaps another tensor");
}

// Public BYOK call order (workspace_bytes == 0): inputs..., outputs..., extra_args...
void gdn_forward(Tensor qkv, Tensor z, Tensor a_proj, Tensor b_raw, Tensor history, Tensor conv_w,
                 Tensor neg_exp_a, Tensor dt_bias, Tensor norm_w, Tensor state, Tensor out,
                 Tensor new_history, Tensor new_state, std::int64_t k_heads_arg,
                 std::int64_t v_heads_arg, std::int64_t k_dim_arg, std::int64_t v_dim_arg,
                 std::int64_t gate_type_arg, double eps_arg) {
    int device = -1;
    const auto dev_status = cudaGetDevice(&device);
    if (dev_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(dev_status));

    for (auto t : {qkv, history, out, new_history})
        validate_bf16_tensor(t, device);
    for (auto t : {z, a_proj, b_raw, conv_w, neg_exp_a, dt_bias, norm_w, state, new_state})
        validate_fp32_tensor(t, device);

    if (k_heads_arg <= 0 || k_heads_arg > INT_MAX || v_heads_arg <= 0 || v_heads_arg > INT_MAX ||
        v_heads_arg % k_heads_arg != 0 || k_dim_arg <= 0 || k_dim_arg > INT_MAX || v_dim_arg <= 0 ||
        v_dim_arg > INT_MAX || (gate_type_arg != 0 && gate_type_arg != 1) ||
        !std::isfinite(eps_arg) || eps_arg <= 0.0)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN received invalid scalar arguments");

    const auto k_heads = static_cast<std::int32_t>(k_heads_arg);
    const auto v_heads = static_cast<std::int32_t>(v_heads_arg);
    const auto k_dim = static_cast<std::int32_t>(k_dim_arg);
    const auto v_dim = static_cast<std::int32_t>(v_dim_arg);
    const std::int64_t val_total = static_cast<std::int64_t>(v_heads) * v_dim;
    const std::int64_t conv_dim = 2LL * static_cast<std::int64_t>(k_heads) * k_dim + val_total;

    if (qkv.ndim() != 2 || z.ndim() != 2 || a_proj.ndim() != 2 || b_raw.ndim() != 2 ||
        history.ndim() != 2 || conv_w.ndim() != 2 || neg_exp_a.ndim() != 1 || dt_bias.ndim() != 1 ||
        norm_w.ndim() != 1 || state.ndim() != 3 || out.ndim() != 2 || new_history.ndim() != 2 ||
        new_state.ndim() != 3)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN operand rank mismatch");

    const std::int64_t seq_len = qkv.shape()[0];
    const std::int64_t kernel_size = conv_w.shape()[1];
    const std::int64_t hist_len = kernel_size - 1;
    if (seq_len <= 0 || seq_len > INT_MAX || kernel_size < 2 || kernel_size > INT_MAX ||
        qkv.shape()[1] != conv_dim || z.shape()[0] != seq_len || z.shape()[1] != val_total ||
        a_proj.shape()[0] != seq_len || a_proj.shape()[1] != v_heads ||
        b_raw.shape()[0] != seq_len || b_raw.shape()[1] != v_heads ||
        history.shape()[0] != hist_len || history.shape()[1] != conv_dim ||
        conv_w.shape()[0] != conv_dim || neg_exp_a.shape()[0] != v_heads ||
        dt_bias.shape()[0] != v_heads || norm_w.shape()[0] != v_dim ||
        state.shape()[0] != v_heads || state.shape()[1] != k_dim || state.shape()[2] != v_dim ||
        out.shape()[0] != seq_len || out.shape()[1] != val_total ||
        new_history.shape()[0] != hist_len || new_history.shape()[1] != conv_dim ||
        new_state.shape()[0] != v_heads || new_state.shape()[1] != k_dim ||
        new_state.shape()[2] != v_dim)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN operand shape mismatch");

    for (auto writable : {out, new_history, new_state}) {
        for (auto input :
             {qkv, z, a_proj, b_raw, history, conv_w, neg_exp_a, dt_bias, norm_w, state})
            require_separate(writable, input);
    }
    require_separate(out, new_history);
    require_separate(out, new_state);
    require_separate(new_history, new_state);

    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    GdnForwardParams params{};
    params.qkv = static_cast<const std::uint16_t*>(tensor_ptr(qkv));
    params.z = static_cast<const float*>(tensor_ptr(z));
    params.a_proj = static_cast<const float*>(tensor_ptr(a_proj));
    params.b_raw = static_cast<const float*>(tensor_ptr(b_raw));
    params.history = static_cast<const std::uint16_t*>(tensor_ptr(history));
    params.conv_w = static_cast<const float*>(tensor_ptr(conv_w));
    params.neg_exp_a = static_cast<const float*>(tensor_ptr(neg_exp_a));
    params.dt_bias = static_cast<const float*>(tensor_ptr(dt_bias));
    params.norm_w = static_cast<const float*>(tensor_ptr(norm_w));
    params.state = static_cast<const float*>(tensor_ptr(state));
    params.out = static_cast<std::uint16_t*>(tensor_ptr(out));
    params.new_history = static_cast<std::uint16_t*>(tensor_ptr(new_history));
    params.new_state = static_cast<float*>(tensor_ptr(new_state));
    params.seq_len = static_cast<std::int32_t>(seq_len);
    params.k_heads = k_heads;
    params.v_heads = v_heads;
    params.k_dim = k_dim;
    params.v_dim = v_dim;
    params.kernel_size = static_cast<std::int32_t>(kernel_size);
    params.gate_type = gate_type_arg == 1 ? GdnGateType::kSigmoid : GdnGateType::kSilu;
    params.eps = static_cast<float>(eps_arg);

    const auto status = trtmc::qwen4_moe::launch_gdn_forward(params, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4-MoE BYOK GDN kernel launch failed: ") +
                                 cudaGetErrorString(status));
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(qwen4_moe_gdn_forward, gdn_forward);
