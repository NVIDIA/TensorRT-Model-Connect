/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_5_moe/runtime/gdn_kernels.h"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <tvm/ffi/c_api.h>

namespace trtmc::qwen3_5_moe {
namespace {

std::atomic<TvmFfiGetStreamFn> g_get_stream{nullptr};
std::atomic<TvmFfiSetErrorFn> g_set_error{nullptr};

} // namespace

void bind_tvm_ffi_env(TvmFfiGetStreamFn get_stream, TvmFfiSetErrorFn set_error) noexcept {
    g_get_stream.store(get_stream, std::memory_order_release);
    g_set_error.store(set_error, std::memory_order_release);
}

} // namespace trtmc::qwen3_5_moe

namespace {

using trtmc::qwen3_5_moe::GdnActDType;
using trtmc::qwen3_5_moe::GdnForwardParams;
using trtmc::qwen3_5_moe::GdnGateType;

struct TensorObjLayout {
    TVMFFIObject header;
    DLTensor tensor;
};
static_assert(offsetof(TensorObjLayout, tensor) == sizeof(TVMFFIObject),
              "TVM-FFI TensorObj DLTensor offset mismatch");

const DLTensor& extract_tensor(const TVMFFIAny& arg) {
    if (arg.type_index == kTVMFFIDLTensorPtr && arg.v_ptr != nullptr)
        return *static_cast<const DLTensor*>(arg.v_ptr);
    if (arg.type_index == kTVMFFITensor && arg.v_obj != nullptr)
        return reinterpret_cast<const TensorObjLayout*>(arg.v_obj)->tensor;
    throw std::invalid_argument("Qwen3.5-MoE BYOK GDN expected a DLTensor argument");
}

std::int64_t extract_int(const TVMFFIAny& arg) {
    if (arg.type_index != kTVMFFIInt)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN expected an integer scalar argument");
    return arg.v_int64;
}

double extract_double(const TVMFFIAny& arg) {
    if (arg.type_index == kTVMFFIFloat)
        return arg.v_float64;
    if (arg.type_index == kTVMFFIInt)
        return static_cast<double>(arg.v_int64);
    throw std::invalid_argument("Qwen3.5-MoE BYOK GDN expected a float scalar argument");
}

bool is_contiguous(const DLTensor& value) {
    if (value.strides == nullptr)
        return true;
    std::int64_t expected_stride = 1;
    for (int axis = value.ndim - 1; axis >= 0; --axis) {
        const std::int64_t dim = value.shape[axis];
        if (dim == 1)
            continue;
        if (value.strides[axis] != expected_stride)
            return false;
        expected_stride *= dim;
    }
    return true;
}

void* tensor_ptr(const DLTensor& value) {
    const auto address = reinterpret_cast<std::uintptr_t>(value.data);
    if (!address || value.byte_offset > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN tensor has an invalid data pointer");
    return reinterpret_cast<void*>(address + value.byte_offset);
}

std::size_t tensor_bytes(const DLTensor& value) {
    if (value.ndim < 1 || value.ndim > 8 || value.shape == nullptr)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN tensor rank is out of range");
    std::size_t elements = 1;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    for (int axis = 0; axis < value.ndim; ++axis) {
        const auto dim = value.shape[axis];
        if (dim <= 0 || static_cast<std::size_t>(dim) > max_size / elements)
            throw std::invalid_argument("Qwen3.5-MoE BYOK GDN tensor has invalid shape");
        elements *= static_cast<std::size_t>(dim);
    }
    const std::size_t itemsize = static_cast<std::size_t>(value.dtype.bits / 8);
    if (itemsize == 0 || elements > max_size / itemsize)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN tensor byte size overflows");
    return elements * itemsize;
}

GdnActDType parse_act_dtype(const DLTensor& value) {
    const auto dtype = value.dtype;
    if (dtype.lanes != 1)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN requires scalar tensor elements");
    if (dtype.code == kDLFloat && dtype.bits == 32)
        return GdnActDType::kFloat32;
    if (dtype.code == kDLFloat && dtype.bits == 16)
        return GdnActDType::kFloat16;
    if (dtype.code == kDLBfloat && dtype.bits == 16)
        return GdnActDType::kBFloat16;
    throw std::invalid_argument("Qwen3.5-MoE BYOK GDN supports float32, float16, and bfloat16");
}

void validate_cuda_tensor(const DLTensor& value, int device, std::size_t alignment) {
    tensor_bytes(value);
    if (value.device.device_type != kDLCUDA || value.device.device_id != device ||
        value.dtype.lanes != 1 || !is_contiguous(value) ||
        reinterpret_cast<std::uintptr_t>(tensor_ptr(value)) % alignment != 0U)
        throw std::invalid_argument(
            "Qwen3.5-MoE BYOK GDN requires aligned contiguous tensors on one CUDA device");
}

void validate_act_tensor(const DLTensor& value, int device, GdnActDType expected) {
    const auto actual = parse_act_dtype(value);
    if (actual != expected)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN activation dtypes disagree");
    const std::size_t align = expected == GdnActDType::kFloat32 ? alignof(float) : 2U;
    validate_cuda_tensor(value, device, align);
}

void validate_fp32_tensor(const DLTensor& value, int device) {
    const auto dtype = value.dtype;
    if (dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN expects float32 parameter/state tensor");
    validate_cuda_tensor(value, device, alignof(float));
}

void validate_workspace(const DLTensor& value, int device) {
    const auto dtype = value.dtype;
    if (dtype.code != kDLUInt || dtype.bits != 8 || dtype.lanes != 1 || value.ndim != 1)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN workspace must be a 1-D uint8 tensor");
    validate_cuda_tensor(value, device, 256U);
}

void require_separate(const DLTensor& a, const DLTensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(a));
    const auto b_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(b));
    const auto a_bytes = tensor_bytes(a);
    const auto b_bytes = tensor_bytes(b);
    if (a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN output/workspace storage overlaps");
}

void check_operand_ranks(const DLTensor& qkv, const DLTensor& z, const DLTensor& a_raw,
                         const DLTensor& b_raw, const DLTensor& conv_state_in,
                         const DLTensor& conv_w, const DLTensor& conv_bias, const DLTensor& A,
                         const DLTensor& dt_bias, const DLTensor& norm_w,
                         const DLTensor& ssm_state_in, const DLTensor& out,
                         const DLTensor& present_conv, const DLTensor& present_ssm) {
    if (qkv.ndim != 2 || z.ndim != 2 || a_raw.ndim != 2 || b_raw.ndim != 2 ||
        conv_state_in.ndim != 2 || conv_w.ndim != 2 || conv_bias.ndim != 1 || A.ndim != 1 ||
        dt_bias.ndim != 1 || norm_w.ndim != 1 || ssm_state_in.ndim != 3 || out.ndim != 2 ||
        present_conv.ndim != 2 || present_ssm.ndim != 3)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN operand rank mismatch");
}

void check_operand_shapes(const DLTensor& qkv, const DLTensor& z, const DLTensor& a_raw,
                          const DLTensor& b_raw, const DLTensor& conv_state_in,
                          const DLTensor& conv_w, const DLTensor& conv_bias, const DLTensor& A,
                          const DLTensor& dt_bias, const DLTensor& norm_w,
                          const DLTensor& ssm_state_in, const DLTensor& out,
                          const DLTensor& present_conv, const DLTensor& present_ssm,
                          std::int64_t seq_len, std::int64_t d_conv, std::int64_t conv_dim,
                          std::int64_t d_inner, std::int32_t num_heads, std::int32_t head_dim) {
    const bool valid_seq = seq_len > 0 && seq_len <= INT_MAX && d_conv > 0 && d_conv <= INT_MAX;
    const bool valid_act =
        qkv.shape[1] == conv_dim && z.shape[0] == seq_len && z.shape[1] == d_inner &&
        a_raw.shape[0] == seq_len && a_raw.shape[1] == num_heads && b_raw.shape[0] == seq_len &&
        b_raw.shape[1] == num_heads && out.shape[0] == seq_len && out.shape[1] == d_inner;
    const bool valid_conv = conv_state_in.shape[0] == conv_dim && conv_w.shape[0] == conv_dim &&
                            conv_w.shape[1] == d_conv && conv_bias.shape[0] == conv_dim &&
                            present_conv.shape[0] == conv_dim && present_conv.shape[1] == d_conv;
    const bool valid_state =
        A.shape[0] == num_heads && dt_bias.shape[0] == num_heads && norm_w.shape[0] == d_inner &&
        ssm_state_in.shape[0] == num_heads && ssm_state_in.shape[1] == head_dim &&
        ssm_state_in.shape[2] == head_dim && present_ssm.shape[0] == num_heads &&
        present_ssm.shape[1] == head_dim && present_ssm.shape[2] == head_dim;
    if (!valid_seq || !valid_act || !valid_conv || !valid_state)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN operand shape mismatch");
}

// Public BYOK call order: inputs..., workspace, outputs..., extra_args...
void gdn_forward(const DLTensor& qkv, const DLTensor& z, const DLTensor& a_raw,
                 const DLTensor& b_raw, const DLTensor& conv_state_in, const DLTensor& conv_w,
                 const DLTensor& conv_bias, const DLTensor& A, const DLTensor& dt_bias,
                 const DLTensor& norm_w, const DLTensor& ssm_state_in, const DLTensor& workspace,
                 const DLTensor& out, const DLTensor& present_conv, const DLTensor& present_ssm,
                 std::int64_t num_heads_arg, std::int64_t num_kv_heads_arg,
                 std::int64_t head_dim_arg, std::int64_t gate_type_arg, double eps_arg) {
    int device = -1;
    const auto dev_status = cudaGetDevice(&device);
    if (dev_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(dev_status));

    const auto act_dtype = parse_act_dtype(qkv);
    for (const DLTensor* t :
         {&qkv, &z, &a_raw, &b_raw, &conv_state_in, &conv_w, &conv_bias, &out, &present_conv})
        validate_act_tensor(*t, device, act_dtype);
    for (const DLTensor* t : {&A, &dt_bias, &norm_w, &ssm_state_in, &present_ssm})
        validate_fp32_tensor(*t, device);
    validate_workspace(workspace, device);

    if (num_heads_arg <= 0 || num_heads_arg > INT_MAX || num_kv_heads_arg <= 0 ||
        num_kv_heads_arg > INT_MAX || head_dim_arg <= 0 || head_dim_arg > INT_MAX ||
        num_heads_arg % num_kv_heads_arg != 0 || (gate_type_arg != 0 && gate_type_arg != 1) ||
        !std::isfinite(eps_arg) || eps_arg <= 0.0)
        throw std::invalid_argument("Qwen3.5-MoE BYOK GDN received invalid scalar arguments");

    const auto num_heads = static_cast<std::int32_t>(num_heads_arg);
    const auto num_kv_heads = static_cast<std::int32_t>(num_kv_heads_arg);
    const auto head_dim = static_cast<std::int32_t>(head_dim_arg);
    const std::int64_t d_inner = static_cast<std::int64_t>(num_heads) * head_dim;
    const std::int64_t conv_dim =
        (2LL * num_kv_heads + num_heads) * static_cast<std::int64_t>(head_dim);

    check_operand_ranks(qkv, z, a_raw, b_raw, conv_state_in, conv_w, conv_bias, A, dt_bias, norm_w,
                        ssm_state_in, out, present_conv, present_ssm);
    const std::int64_t seq_len = qkv.shape[0];
    const std::int64_t d_conv = conv_state_in.shape[1];
    check_operand_shapes(qkv, z, a_raw, b_raw, conv_state_in, conv_w, conv_bias, A, dt_bias, norm_w,
                         ssm_state_in, out, present_conv, present_ssm, seq_len, d_conv, conv_dim,
                         d_inner, num_heads, head_dim);

    const auto required_ws = trtmc::qwen3_5_moe::gdn_workspace_bytes(
        seq_len, static_cast<std::int32_t>(conv_dim), num_heads, head_dim);
    if (required_ws < 0 || workspace.shape[0] < required_ws)
        throw std::invalid_argument(
            "Qwen3.5-MoE BYOK GDN workspace is too small for sequence length");

    for (const DLTensor* writable : {&out, &present_conv, &present_ssm}) {
        require_separate(*writable, workspace);
        for (const DLTensor* input : {&qkv, &z, &a_raw, &b_raw, &conv_state_in, &conv_w, &conv_bias,
                                      &A, &dt_bias, &norm_w, &ssm_state_in})
            require_separate(*writable, *input);
    }
    for (const DLTensor* input : {&qkv, &z, &a_raw, &b_raw, &conv_state_in, &conv_w, &conv_bias, &A,
                                  &dt_bias, &norm_w, &ssm_state_in})
        require_separate(workspace, *input);
    require_separate(out, present_conv);
    require_separate(out, present_ssm);
    require_separate(present_conv, present_ssm);

    auto* get_stream = trtmc::qwen3_5_moe::g_get_stream.load(std::memory_order_acquire);
    if (!get_stream)
        throw std::runtime_error("Qwen3.5-MoE BYOK GDN stream resolver was not initialized");
    const auto stream = reinterpret_cast<cudaStream_t>(get_stream(kDLCUDA, device));
    GdnForwardParams params{};
    params.qkv = tensor_ptr(qkv);
    params.z = tensor_ptr(z);
    params.a_raw = tensor_ptr(a_raw);
    params.b_raw = tensor_ptr(b_raw);
    params.conv_state_in = tensor_ptr(conv_state_in);
    params.conv_w = tensor_ptr(conv_w);
    params.conv_bias = tensor_ptr(conv_bias);
    params.A = static_cast<const float*>(tensor_ptr(A));
    params.dt_bias = static_cast<const float*>(tensor_ptr(dt_bias));
    params.norm_w = static_cast<const float*>(tensor_ptr(norm_w));
    params.ssm_state_in = static_cast<const float*>(tensor_ptr(ssm_state_in));
    params.workspace = tensor_ptr(workspace);
    params.workspace_bytes = static_cast<std::size_t>(workspace.shape[0]);
    params.out = tensor_ptr(out);
    params.present_conv = tensor_ptr(present_conv);
    params.present_ssm = static_cast<float*>(tensor_ptr(present_ssm));
    params.seq_len = static_cast<std::int32_t>(seq_len);
    params.conv_dim = static_cast<std::int32_t>(conv_dim);
    params.d_conv = static_cast<std::int32_t>(d_conv);
    params.num_heads = num_heads;
    params.num_kv_heads = num_kv_heads;
    params.head_dim = head_dim;
    params.act_dtype = act_dtype;
    params.gate_type = gate_type_arg == 1 ? GdnGateType::kSigmoid : GdnGateType::kSilu;
    params.eps = static_cast<float>(eps_arg);

    const auto status = trtmc::qwen3_5_moe::launch_gdn_forward(params, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Qwen3.5-MoE BYOK GDN kernel launch failed: ") +
                                 cudaGetErrorString(status));
}

} // namespace

extern "C" TVM_FFI_DLL_EXPORT int __tvm_ffi_qwen3_5_moe_gdn_forward(void* /*self*/,
                                                                    const TVMFFIAny* args,
                                                                    std::int32_t num_args,
                                                                    TVMFFIAny* result) noexcept {
    try {
        if (num_args != 20 || args == nullptr)
            throw std::invalid_argument("Qwen3.5-MoE BYOK GDN expected 20 arguments, got " +
                                        std::to_string(num_args));
        gdn_forward(extract_tensor(args[0]), extract_tensor(args[1]), extract_tensor(args[2]),
                    extract_tensor(args[3]), extract_tensor(args[4]), extract_tensor(args[5]),
                    extract_tensor(args[6]), extract_tensor(args[7]), extract_tensor(args[8]),
                    extract_tensor(args[9]), extract_tensor(args[10]), extract_tensor(args[11]),
                    extract_tensor(args[12]), extract_tensor(args[13]), extract_tensor(args[14]),
                    extract_int(args[15]), extract_int(args[16]), extract_int(args[17]),
                    extract_int(args[18]), extract_double(args[19]));
        if (result != nullptr) {
            result->type_index = kTVMFFINone;
            result->zero_padding = 0;
            result->v_int64 = 0;
        }
        return 0;
    } catch (const std::invalid_argument& err) {
        if (auto* set_error = trtmc::qwen3_5_moe::g_set_error.load(std::memory_order_acquire))
            set_error("ValueError", err.what());
        return -1;
    } catch (const std::exception& err) {
        if (auto* set_error = trtmc::qwen3_5_moe::g_set_error.load(std::memory_order_acquire))
            set_error("RuntimeError", err.what());
        return -1;
    } catch (...) {
        if (auto* set_error = trtmc::qwen3_5_moe::g_set_error.load(std::memory_order_acquire))
            set_error("RuntimeError", "Qwen3.5-MoE BYOK GDN failed with unknown exception");
        return -1;
    }
}
