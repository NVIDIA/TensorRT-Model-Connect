/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo_hybrid/runtime/gdn_kernels.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {

using Tensor = tvm::ffi::TensorView;
using trtmc::olmo_hybrid::GdnForwardParams;

void* tensor_ptr(Tensor value) {
    const auto address = reinterpret_cast<std::uintptr_t>(value.data_ptr());
    if (!address || value.byte_offset() > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN tensor has an invalid data pointer");
    return reinterpret_cast<void*>(address + value.byte_offset());
}

std::size_t tensor_bytes(Tensor value) {
    if (value.ndim() < 1 || value.ndim() > 8)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN tensor rank is out of range");
    std::size_t elements = 1;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    for (int axis = 0; axis < value.ndim(); ++axis) {
        const auto dim = value.shape()[axis];
        if (dim <= 0 || static_cast<std::size_t>(dim) > max_size / elements)
            throw std::invalid_argument("Olmo Hybrid BYOK GDN tensor has invalid shape");
        elements *= static_cast<std::size_t>(dim);
    }
    const std::size_t itemsize = static_cast<std::size_t>(value.dtype().bits / 8);
    if (itemsize == 0 || elements > max_size / itemsize)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN tensor byte size overflows");
    return elements * itemsize;
}

void validate_cuda_tensor(Tensor value, int device, std::size_t alignment) {
    tensor_bytes(value);
    if (value.device().device_type != kDLCUDA || value.device().device_id != device ||
        value.dtype().lanes != 1 || !value.IsContiguous() ||
        reinterpret_cast<std::uintptr_t>(tensor_ptr(value)) % alignment != 0U)
        throw std::invalid_argument(
            "Olmo Hybrid BYOK GDN requires aligned contiguous tensors on one CUDA device");
}

void validate_bf16_tensor(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLBfloat || dtype.bits != 16 || dtype.lanes != 1)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN expects bfloat16 activation tensor");
    validate_cuda_tensor(value, device, 2U);
}

void validate_fp32_tensor(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN expects float32 parameter/state tensor");
    validate_cuda_tensor(value, device, alignof(float));
}

void validate_workspace(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLUInt || dtype.bits != 8 || dtype.lanes != 1 || value.ndim() != 1)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN workspace must be a 1-D uint8 tensor");
    validate_cuda_tensor(value, device, 256U);
}

void require_separate(Tensor a, Tensor b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(a));
    const auto b_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(b));
    const auto a_bytes = tensor_bytes(a);
    const auto b_bytes = tensor_bytes(b);
    if (a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN output/workspace storage overlaps");
}

void require_shape(Tensor value, std::initializer_list<std::int64_t> expected) {
    if (value.ndim() != static_cast<int>(expected.size()))
        throw std::invalid_argument("Olmo Hybrid BYOK GDN operand rank mismatch");
    int axis = 0;
    for (const auto dim : expected) {
        if (value.shape()[axis++] != dim)
            throw std::invalid_argument("Olmo Hybrid BYOK GDN operand shape mismatch");
    }
}

void validate_shapes(Tensor qkv, Tensor gate, Tensor a_raw, Tensor b_raw, Tensor conv_state_in,
                     Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w, Tensor state_in,
                     Tensor out, Tensor present_conv, Tensor present_state, std::int64_t seq_len,
                     std::int32_t num_heads, std::int32_t key_dim, std::int32_t value_dim,
                     std::int32_t kernel_size) {
    const std::int64_t value_width = static_cast<std::int64_t>(num_heads) * value_dim;
    const std::int64_t conv_width =
        static_cast<std::int64_t>(num_heads) * (2LL * key_dim + value_dim);
    require_shape(qkv, {seq_len, conv_width});
    require_shape(gate, {seq_len, value_width});
    require_shape(a_raw, {seq_len, num_heads});
    require_shape(b_raw, {seq_len, num_heads});
    require_shape(conv_state_in, {kernel_size - 1, conv_width});
    require_shape(conv_w, {kernel_size, conv_width});
    require_shape(a_log, {num_heads});
    require_shape(dt_bias, {num_heads});
    require_shape(norm_w, {value_dim});
    require_shape(state_in, {num_heads, key_dim, value_dim});
    require_shape(out, {seq_len, value_width});
    require_shape(present_conv, {kernel_size - 1, conv_width});
    require_shape(present_state, {num_heads, key_dim, value_dim});
}

// Public BYOK call order: inputs..., workspace, outputs..., extra_args...
void gdn_forward(Tensor qkv, Tensor gate, Tensor a_raw, Tensor b_raw, Tensor conv_state_in,
                 Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w, Tensor state_in,
                 Tensor workspace, Tensor out, Tensor present_conv, Tensor present_state,
                 std::int64_t num_heads_arg, std::int64_t key_dim_arg, std::int64_t value_dim_arg,
                 std::int64_t kernel_size_arg, std::int64_t scale_beta_arg, double norm_eps_arg) {
    int device = -1;
    const auto dev_status = cudaGetDevice(&device);
    if (dev_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(dev_status));

    for (auto t : {qkv, gate, a_raw, b_raw, conv_state_in, conv_w, out, present_conv})
        validate_bf16_tensor(t, device);
    for (auto t : {a_log, dt_bias, norm_w, state_in, present_state})
        validate_fp32_tensor(t, device);
    validate_workspace(workspace, device);

    if (num_heads_arg <= 0 || num_heads_arg > 128 || key_dim_arg <= 0 || key_dim_arg > 256 ||
        value_dim_arg <= 0 || value_dim_arg > 512 || kernel_size_arg < 2 || kernel_size_arg > 8 ||
        (scale_beta_arg != 0 && scale_beta_arg != 1) || !std::isfinite(norm_eps_arg) ||
        norm_eps_arg <= 0.0)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN received invalid scalar arguments");

    const auto num_heads = static_cast<std::int32_t>(num_heads_arg);
    const auto key_dim = static_cast<std::int32_t>(key_dim_arg);
    const auto value_dim = static_cast<std::int32_t>(value_dim_arg);
    const auto kernel_size = static_cast<std::int32_t>(kernel_size_arg);
    if (qkv.ndim() != 2 || qkv.shape()[0] <= 0 || qkv.shape()[0] > INT_MAX)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN received invalid sequence length");
    const std::int64_t seq_len = qkv.shape()[0];
    validate_shapes(qkv, gate, a_raw, b_raw, conv_state_in, conv_w, a_log, dt_bias, norm_w,
                    state_in, out, present_conv, present_state, seq_len, num_heads, key_dim,
                    value_dim, kernel_size);

    const auto required_ws =
        trtmc::olmo_hybrid::gdn_workspace_bytes(seq_len, num_heads, key_dim, value_dim);
    if (required_ws < 0 || workspace.shape()[0] < required_ws)
        throw std::invalid_argument("Olmo Hybrid BYOK GDN workspace is smaller than required");

    const Tensor outputs[] = {out, present_conv, present_state};
    for (int i = 0; i < 3; ++i) {
        require_separate(outputs[i], workspace);
        for (int j = i + 1; j < 3; ++j)
            require_separate(outputs[i], outputs[j]);
    }
    for (auto in_t :
         {qkv, gate, a_raw, b_raw, conv_state_in, conv_w, a_log, dt_bias, norm_w, state_in}) {
        require_separate(in_t, workspace);
        for (int i = 0; i < 3; ++i)
            require_separate(in_t, outputs[i]);
    }

    auto* stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    GdnForwardParams params{};
    params.qkv = tensor_ptr(qkv);
    params.gate = tensor_ptr(gate);
    params.a_raw = tensor_ptr(a_raw);
    params.b_raw = tensor_ptr(b_raw);
    params.conv_state_in = tensor_ptr(conv_state_in);
    params.conv_w = tensor_ptr(conv_w);
    params.a_log = static_cast<const float*>(tensor_ptr(a_log));
    params.dt_bias = static_cast<const float*>(tensor_ptr(dt_bias));
    params.norm_w = static_cast<const float*>(tensor_ptr(norm_w));
    params.state_in = static_cast<const float*>(tensor_ptr(state_in));
    params.workspace = tensor_ptr(workspace);
    params.workspace_bytes = static_cast<std::size_t>(workspace.shape()[0]);
    params.out = tensor_ptr(out);
    params.present_conv = tensor_ptr(present_conv);
    params.present_state = static_cast<float*>(tensor_ptr(present_state));
    params.seq_len = static_cast<std::int32_t>(seq_len);
    params.num_heads = num_heads;
    params.key_dim = key_dim;
    params.value_dim = value_dim;
    params.kernel_size = kernel_size;
    params.scale_beta = scale_beta_arg != 0;
    params.norm_eps = static_cast<float>(norm_eps_arg);

    const auto status = trtmc::olmo_hybrid::launch_gdn_forward(params, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Olmo Hybrid BYOK GDN kernel launch failed: ") +
                                 cudaGetErrorString(status));
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(olmo_hybrid_gdn_forward, gdn_forward)
