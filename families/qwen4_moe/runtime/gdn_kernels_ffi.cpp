/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen4_moe/runtime/gdn_kernels.h"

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

namespace trtmc::qwen4_moe {
namespace {

std::atomic<TvmFfiGetStreamFn> g_get_stream{nullptr};
std::atomic<TvmFfiSetErrorFn> g_set_error{nullptr};

} // namespace

void bind_tvm_ffi_env(TvmFfiGetStreamFn get_stream, TvmFfiSetErrorFn set_error) noexcept {
    g_get_stream.store(get_stream, std::memory_order_release);
    g_set_error.store(set_error, std::memory_order_release);
}

} // namespace trtmc::qwen4_moe

namespace {

using trtmc::qwen4_moe::GdnForwardParams;
using trtmc::qwen4_moe::GdnGateType;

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
    throw std::invalid_argument("Qwen4-MoE BYOK GDN expected a DLTensor argument");
}

std::int64_t extract_int(const TVMFFIAny& arg) {
    if (arg.type_index != kTVMFFIInt)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN expected an integer scalar argument");
    return arg.v_int64;
}

double extract_double(const TVMFFIAny& arg) {
    if (arg.type_index == kTVMFFIFloat)
        return arg.v_float64;
    if (arg.type_index == kTVMFFIInt)
        return static_cast<double>(arg.v_int64);
    throw std::invalid_argument("Qwen4-MoE BYOK GDN expected a float scalar argument");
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
        throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor has an invalid data pointer");
    return reinterpret_cast<void*>(address + value.byte_offset);
}

std::size_t tensor_bytes(const DLTensor& value) {
    if (value.ndim < 1 || value.ndim > 8 || value.shape == nullptr)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor rank is out of range");
    std::size_t elements = 1;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    for (int axis = 0; axis < value.ndim; ++axis) {
        const auto dim = value.shape[axis];
        if (dim <= 0 || static_cast<std::size_t>(dim) > max_size / elements)
            throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor has invalid shape");
        elements *= static_cast<std::size_t>(dim);
    }
    const std::size_t itemsize = static_cast<std::size_t>(value.dtype.bits / 8);
    if (itemsize == 0 || elements > max_size / itemsize)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN tensor byte size overflows");
    return elements * itemsize;
}

void validate_cuda_tensor(const DLTensor& value, int device, std::size_t alignment) {
    tensor_bytes(value);
    if (value.device.device_type != kDLCUDA || value.device.device_id != device ||
        value.dtype.lanes != 1 || !is_contiguous(value) ||
        reinterpret_cast<std::uintptr_t>(tensor_ptr(value)) % alignment != 0U)
        throw std::invalid_argument(
            "Qwen4-MoE BYOK GDN requires aligned contiguous tensors on one CUDA device");
}

void validate_bf16_tensor(const DLTensor& value, int device) {
    const auto dtype = value.dtype;
    if (dtype.code != kDLBfloat || dtype.bits != 16 || dtype.lanes != 1)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN expects bfloat16 tensor");
    validate_cuda_tensor(value, device, sizeof(std::uint16_t));
}

void validate_fp32_tensor(const DLTensor& value, int device) {
    const auto dtype = value.dtype;
    if (dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN expects float32 tensor");
    validate_cuda_tensor(value, device, alignof(float));
}

void require_separate(const DLTensor& a, const DLTensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(a));
    const auto b_begin = reinterpret_cast<std::uintptr_t>(tensor_ptr(b));
    const auto a_bytes = tensor_bytes(a);
    const auto b_bytes = tensor_bytes(b);
    if (a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN output storage overlaps another tensor");
}

void check_operand_ranks(const DLTensor& qkv, const DLTensor& z, const DLTensor& a_proj,
                         const DLTensor& b_raw, const DLTensor& history, const DLTensor& conv_w,
                         const DLTensor& neg_exp_a, const DLTensor& dt_bias, const DLTensor& norm_w,
                         const DLTensor& state, const DLTensor& out, const DLTensor& new_history,
                         const DLTensor& new_state) {
    if (qkv.ndim != 2 || z.ndim != 2 || a_proj.ndim != 2 || b_raw.ndim != 2 || history.ndim != 2 ||
        conv_w.ndim != 2 || neg_exp_a.ndim != 1 || dt_bias.ndim != 1 || norm_w.ndim != 1 ||
        state.ndim != 3 || out.ndim != 2 || new_history.ndim != 2 || new_state.ndim != 3)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN operand rank mismatch");
}

void check_operand_shapes(const DLTensor& qkv, const DLTensor& z, const DLTensor& a_proj,
                          const DLTensor& b_raw, const DLTensor& history, const DLTensor& conv_w,
                          const DLTensor& neg_exp_a, const DLTensor& dt_bias,
                          const DLTensor& norm_w, const DLTensor& state, const DLTensor& out,
                          const DLTensor& new_history, const DLTensor& new_state,
                          std::int64_t seq_len, std::int64_t kernel_size, std::int64_t conv_dim,
                          std::int64_t val_total, std::int32_t v_heads, std::int32_t k_dim,
                          std::int32_t v_dim) {
    const std::int64_t hist_len = kernel_size - 1;
    const bool valid_seq =
        seq_len > 0 && seq_len <= INT_MAX && kernel_size >= 2 && kernel_size <= INT_MAX;
    const bool valid_act =
        qkv.shape[1] == conv_dim && z.shape[0] == seq_len && z.shape[1] == val_total &&
        a_proj.shape[0] == seq_len && a_proj.shape[1] == v_heads && b_raw.shape[0] == seq_len &&
        b_raw.shape[1] == v_heads && out.shape[0] == seq_len && out.shape[1] == val_total;
    const bool valid_conv = history.shape[0] == hist_len && history.shape[1] == conv_dim &&
                            conv_w.shape[0] == conv_dim && new_history.shape[0] == hist_len &&
                            new_history.shape[1] == conv_dim;
    const bool valid_state =
        neg_exp_a.shape[0] == v_heads && dt_bias.shape[0] == v_heads && norm_w.shape[0] == v_dim &&
        state.shape[0] == v_heads && state.shape[1] == k_dim && state.shape[2] == v_dim &&
        new_state.shape[0] == v_heads && new_state.shape[1] == k_dim && new_state.shape[2] == v_dim;
    if (!valid_seq || !valid_act || !valid_conv || !valid_state)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN operand shape mismatch");
}

// Public BYOK call order (workspace_bytes == 0): inputs..., outputs..., extra_args...
void gdn_forward(const DLTensor& qkv, const DLTensor& z, const DLTensor& a_proj,
                 const DLTensor& b_raw, const DLTensor& history, const DLTensor& conv_w,
                 const DLTensor& neg_exp_a, const DLTensor& dt_bias, const DLTensor& norm_w,
                 const DLTensor& state, const DLTensor& out, const DLTensor& new_history,
                 const DLTensor& new_state, std::int64_t k_heads_arg, std::int64_t v_heads_arg,
                 std::int64_t k_dim_arg, std::int64_t v_dim_arg, std::int64_t gate_type_arg,
                 double eps_arg) {
    int device = -1;
    const auto dev_status = cudaGetDevice(&device);
    if (dev_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(dev_status));

    for (const DLTensor* t : {&qkv, &history, &out, &new_history})
        validate_bf16_tensor(*t, device);
    for (const DLTensor* t :
         {&z, &a_proj, &b_raw, &conv_w, &neg_exp_a, &dt_bias, &norm_w, &state, &new_state})
        validate_fp32_tensor(*t, device);

    if (k_heads_arg <= 0 || k_heads_arg > INT_MAX || v_heads_arg <= 0 || v_heads_arg > INT_MAX ||
        v_heads_arg % k_heads_arg != 0 || k_dim_arg <= 0 || k_dim_arg > INT_MAX || v_dim_arg <= 0 ||
        v_dim_arg > INT_MAX || (gate_type_arg != 0 && gate_type_arg != 1) ||
        !std::isfinite(eps_arg) || eps_arg <= 0.0)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN received invalid scalar arguments");

    const auto k_heads = static_cast<std::int32_t>(k_heads_arg);
    const auto v_heads = static_cast<std::int32_t>(v_heads_arg);
    const auto k_dim = static_cast<std::int32_t>(k_dim_arg);
    const auto v_dim = static_cast<std::int32_t>(v_dim_arg);
    if (v_heads_arg > INT_MAX / v_dim_arg || k_dim_arg > INT_MAX / 2 ||
        k_heads_arg > (INT_MAX - v_heads_arg * v_dim_arg) / (2 * k_dim_arg))
        throw std::invalid_argument("Qwen4-MoE BYOK GDN dimensions overflow 32-bit indexing");
    const std::int64_t val_total = v_heads_arg * v_dim_arg;
    const std::int64_t conv_dim = 2LL * k_heads_arg * k_dim_arg + val_total;

    check_operand_ranks(qkv, z, a_proj, b_raw, history, conv_w, neg_exp_a, dt_bias, norm_w, state,
                        out, new_history, new_state);
    const std::int64_t seq_len = qkv.shape[0];
    const std::int64_t kernel_size = conv_w.shape[1];
    check_operand_shapes(qkv, z, a_proj, b_raw, history, conv_w, neg_exp_a, dt_bias, norm_w, state,
                         out, new_history, new_state, seq_len, kernel_size, conv_dim, val_total,
                         v_heads, k_dim, v_dim);
    const std::int64_t hist_len = kernel_size - 1;
    if (seq_len > INT_MAX / v_heads_arg ||
        hist_len > (static_cast<std::int64_t>(INT_MAX) * 256LL - 255LL) / conv_dim)
        throw std::invalid_argument("Qwen4-MoE BYOK GDN launch grid dimensions overflow");

    for (const DLTensor* writable : {&out, &new_history, &new_state}) {
        for (const DLTensor* input :
             {&qkv, &z, &a_proj, &b_raw, &history, &conv_w, &neg_exp_a, &dt_bias, &norm_w, &state})
            require_separate(*writable, *input);
    }
    require_separate(out, new_history);
    require_separate(out, new_state);
    require_separate(new_history, new_state);

    auto* get_stream = trtmc::qwen4_moe::g_get_stream.load(std::memory_order_acquire);
    if (!get_stream)
        throw std::runtime_error("Qwen4-MoE BYOK GDN stream resolver was not initialized");
    const auto stream = reinterpret_cast<cudaStream_t>(get_stream(kDLCUDA, device));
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

extern "C" TVM_FFI_DLL_EXPORT int __tvm_ffi_qwen4_moe_gdn_forward(void* /*self*/,
                                                                  const TVMFFIAny* args,
                                                                  std::int32_t num_args,
                                                                  TVMFFIAny* result) noexcept {
    try {
        if (num_args != 19 || args == nullptr)
            throw std::invalid_argument("Qwen4-MoE BYOK GDN expected 19 arguments, got " +
                                        std::to_string(num_args));
        gdn_forward(extract_tensor(args[0]), extract_tensor(args[1]), extract_tensor(args[2]),
                    extract_tensor(args[3]), extract_tensor(args[4]), extract_tensor(args[5]),
                    extract_tensor(args[6]), extract_tensor(args[7]), extract_tensor(args[8]),
                    extract_tensor(args[9]), extract_tensor(args[10]), extract_tensor(args[11]),
                    extract_tensor(args[12]), extract_int(args[13]), extract_int(args[14]),
                    extract_int(args[15]), extract_int(args[16]), extract_int(args[17]),
                    extract_double(args[18]));
        if (result != nullptr) {
            result->type_index = kTVMFFINone;
            result->zero_padding = 0;
            result->v_int64 = 0;
        }
        return 0;
    } catch (const std::invalid_argument& err) {
        if (auto* set_error = trtmc::qwen4_moe::g_set_error.load(std::memory_order_acquire))
            set_error("ValueError", err.what());
        return -1;
    } catch (const std::exception& err) {
        if (auto* set_error = trtmc::qwen4_moe::g_set_error.load(std::memory_order_acquire))
            set_error("RuntimeError", err.what());
        return -1;
    } catch (...) {
        if (auto* set_error = trtmc::qwen4_moe::g_set_error.load(std::memory_order_acquire))
            set_error("RuntimeError", "Qwen4-MoE BYOK GDN failed with unknown exception");
        return -1;
    }
}
