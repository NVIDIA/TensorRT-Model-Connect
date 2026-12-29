/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dory2/runtime/gdp_kernels.h"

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
using trtmc::dory2::GdpForwardParams;

void* tensor_ptr(Tensor value) {
    const auto address = reinterpret_cast<std::uintptr_t>(value.data_ptr());
    if (!address || value.byte_offset() > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::invalid_argument("Dory2 BYOK GDP tensor has an invalid data pointer");
    return reinterpret_cast<void*>(address + value.byte_offset());
}

std::size_t tensor_bytes(Tensor value) {
    if (value.ndim() < 1 || value.ndim() > 8)
        throw std::invalid_argument("Dory2 BYOK GDP tensor rank is out of range");
    std::size_t elements = 1;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    for (int axis = 0; axis < value.ndim(); ++axis) {
        const auto dim = value.shape()[axis];
        if (dim <= 0 || static_cast<std::size_t>(dim) > max_size / elements)
            throw std::invalid_argument("Dory2 BYOK GDP tensor has invalid shape");
        elements *= static_cast<std::size_t>(dim);
    }
    const std::size_t itemsize = static_cast<std::size_t>(value.dtype().bits / 8);
    if (itemsize == 0 || elements > max_size / itemsize)
        throw std::invalid_argument("Dory2 BYOK GDP tensor byte size overflows");
    return elements * itemsize;
}

void validate_cuda_tensor(Tensor value, int device, std::size_t alignment) {
    tensor_bytes(value);
    if (value.device().device_type != kDLCUDA || value.device().device_id != device ||
        value.dtype().lanes != 1 || !value.IsContiguous() ||
        reinterpret_cast<std::uintptr_t>(tensor_ptr(value)) % alignment != 0U)
        throw std::invalid_argument(
            "Dory2 BYOK GDP requires aligned contiguous tensors on one CUDA device");
}

void validate_bf16_tensor(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLBfloat || dtype.bits != 16 || dtype.lanes != 1)
        throw std::invalid_argument("Dory2 BYOK GDP expects bfloat16 activation tensor");
    validate_cuda_tensor(value, device, 2U);
}

void validate_fp32_tensor(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1)
        throw std::invalid_argument("Dory2 BYOK GDP expects float32 parameter/state tensor");
    validate_cuda_tensor(value, device, alignof(float));
}

void validate_workspace(Tensor value, int device) {
    const auto dtype = value.dtype();
    if (dtype.code != kDLUInt || dtype.bits != 8 || dtype.lanes != 1 || value.ndim() != 1)
        throw std::invalid_argument("Dory2 BYOK GDP workspace must be a 1-D uint8 tensor");
    validate_cuda_tensor(value, device, 256U);
}

void require_separate(Tensor a, Tensor b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(a));
    const auto b_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(b));
    const auto a_bytes = tensor_bytes(a);
    const auto b_bytes = tensor_bytes(b);
    if (a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes)
        throw std::invalid_argument("Dory2 BYOK GDP output/workspace storage overlaps");
}

void require_shape(Tensor value, std::initializer_list<std::int64_t> expected) {
    if (value.ndim() != static_cast<int>(expected.size()))
        throw std::invalid_argument("Dory2 BYOK GDP operand rank mismatch");
    int axis = 0;
    for (const auto dim : expected) {
        if (value.shape()[axis++] != dim)
            throw std::invalid_argument("Dory2 BYOK GDP operand shape mismatch");
    }
}

void validate_shapes(Tensor mixed, Tensor gate, Tensor a_raw, Tensor b_raw, Tensor conv_state_in,
                     Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w, Tensor state_in,
                     Tensor out, Tensor present_conv, Tensor present_state, std::int64_t seq_len,
                     std::int32_t num_key_heads, std::int32_t num_value_heads, std::int32_t key_dim,
                     std::int32_t value_dim, std::int32_t kernel_size,
                     std::int32_t num_householder) {
    const std::int64_t value_width = static_cast<std::int64_t>(num_value_heads) * value_dim;
    const std::int64_t key_width = static_cast<std::int64_t>(num_key_heads) * key_dim;
    const std::int64_t conv_width = static_cast<std::int64_t>(num_householder) * value_width +
                                    static_cast<std::int64_t>(num_householder + 1) * key_width;
    require_shape(mixed, {seq_len, conv_width});
    require_shape(gate, {seq_len, value_width});
    require_shape(a_raw, {seq_len, num_value_heads});
    require_shape(b_raw, {seq_len, static_cast<std::int64_t>(num_householder) * num_value_heads});
    require_shape(conv_state_in, {kernel_size - 1, conv_width});
    require_shape(conv_w, {kernel_size, conv_width});
    require_shape(a_log, {num_value_heads});
    require_shape(dt_bias, {num_value_heads});
    require_shape(norm_w, {value_width});
    require_shape(state_in, {num_value_heads, key_dim, value_dim});
    require_shape(out, {seq_len, value_width});
    require_shape(present_conv, {kernel_size - 1, conv_width});
    require_shape(present_state, {num_value_heads, key_dim, value_dim});
}

// Public BYOK call order: inputs..., workspace, outputs..., extra_args...
void gdp_forward(Tensor mixed, Tensor gate, Tensor a_raw, Tensor b_raw, Tensor conv_state_in,
                 Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w, Tensor state_in,
                 Tensor workspace, Tensor out, Tensor present_conv, Tensor present_state,
                 std::int64_t num_key_heads_arg, std::int64_t num_value_heads_arg,
                 std::int64_t key_dim_arg, std::int64_t value_dim_arg, std::int64_t kernel_size_arg,
                 std::int64_t num_householder_arg, double norm_eps_arg) {
    int device = -1;
    const auto dev_status = cudaGetDevice(&device);
    if (dev_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(dev_status));

    for (auto t : {mixed, gate, a_raw, b_raw, conv_state_in, conv_w, out, present_conv})
        validate_bf16_tensor(t, device);
    for (auto t : {a_log, dt_bias, norm_w, state_in, present_state})
        validate_fp32_tensor(t, device);
    validate_workspace(workspace, device);

    if (num_key_heads_arg <= 0 || num_key_heads_arg > 128 || num_value_heads_arg <= 0 ||
        num_value_heads_arg > 256 || num_value_heads_arg % num_key_heads_arg != 0 ||
        key_dim_arg <= 0 || key_dim_arg > 256 || value_dim_arg <= 0 || value_dim_arg > 256 ||
        kernel_size_arg < 2 || kernel_size_arg > 8 || num_householder_arg <= 0 ||
        num_householder_arg > 8 || !std::isfinite(norm_eps_arg) || norm_eps_arg <= 0.0)
        throw std::invalid_argument("Dory2 BYOK GDP received invalid scalar arguments");

    const auto num_key_heads = static_cast<std::int32_t>(num_key_heads_arg);
    const auto num_value_heads = static_cast<std::int32_t>(num_value_heads_arg);
    const auto key_dim = static_cast<std::int32_t>(key_dim_arg);
    const auto value_dim = static_cast<std::int32_t>(value_dim_arg);
    const auto kernel_size = static_cast<std::int32_t>(kernel_size_arg);
    const auto num_householder = static_cast<std::int32_t>(num_householder_arg);

    if (mixed.ndim() != 2 || mixed.shape()[0] <= 0 || mixed.shape()[0] > INT_MAX)
        throw std::invalid_argument("Dory2 BYOK GDP received invalid sequence length");
    const std::int64_t seq_len = mixed.shape()[0];
    validate_shapes(mixed, gate, a_raw, b_raw, conv_state_in, conv_w, a_log, dt_bias, norm_w,
                    state_in, out, present_conv, present_state, seq_len, num_key_heads,
                    num_value_heads, key_dim, value_dim, kernel_size, num_householder);

    const auto required_ws = trtmc::dory2::gdp_workspace_bytes(
        seq_len, num_key_heads, num_value_heads, key_dim, value_dim, num_householder);
    if (required_ws < 0 || workspace.shape()[0] < required_ws)
        throw std::invalid_argument("Dory2 BYOK GDP workspace is smaller than required");

    const Tensor outputs[] = {out, present_conv, present_state};
    for (int i = 0; i < 3; ++i) {
        require_separate(outputs[i], workspace);
        for (int j = i + 1; j < 3; ++j)
            require_separate(outputs[i], outputs[j]);
    }
    for (auto in_t :
         {mixed, gate, a_raw, b_raw, conv_state_in, conv_w, a_log, dt_bias, norm_w, state_in}) {
        require_separate(in_t, workspace);
        for (int i = 0; i < 3; ++i)
            require_separate(in_t, outputs[i]);
    }

    auto* stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    GdpForwardParams params{};
    params.mixed = tensor_ptr(mixed);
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
    params.num_key_heads = num_key_heads;
    params.num_value_heads = num_value_heads;
    params.key_dim = key_dim;
    params.value_dim = value_dim;
    params.kernel_size = kernel_size;
    params.num_householder = num_householder;
    params.norm_eps = static_cast<float>(norm_eps_arg);

    const auto status = trtmc::dory2::launch_gdp_forward(params, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Dory2 BYOK GDP kernel launch failed: ") +
                                 cudaGetErrorString(status));
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(dory2_gdp_forward, gdp_forward)
