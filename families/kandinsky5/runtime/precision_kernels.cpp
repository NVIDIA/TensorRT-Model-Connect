/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <ATen/Context.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/gelu.h>
#include <ATen/ops/layer_norm.h>
#include <ATen/ops/linear.h>
#include <ATen/ops/rms_norm.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/silu.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <vector>

namespace {
using View = tvm::ffi::TensorView;

at::Tensor wrap(View view, int device, at::IntArrayRef projected_shape = {}) {
    const auto dtype = view.dtype();
    const int rank = projected_shape.empty() ? 4 : 3;
    if (view.ndim() != rank || view.device().device_type != kDLCUDA ||
        view.device().device_id != device || dtype.code != kDLFloat || dtype.bits != 32 ||
        dtype.lanes != 1 || !view.IsContiguous() || !view.data_ptr() || view.byte_offset() != 0) {
        throw std::invalid_argument("Kandinsky 5 attention requires contiguous FP32 CUDA tensors");
    }
    auto shape = view.shape();
    auto options = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
    if (!projected_shape.empty()) {
        if (shape[0] != projected_shape[0] || shape[1] != projected_shape[1] ||
            shape[2] != projected_shape[2] * projected_shape[3]) {
            throw std::invalid_argument("Kandinsky 5 flattened attention shape disagrees");
        }
        return at::from_blob(view.data_ptr(), projected_shape, options);
    }
    return at::from_blob(view.data_ptr(), {shape[0], shape[1], shape[2], shape[3]}, options);
}

void attention(View query, View key, View value, View output) {
    const int device = query.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    at::NoTF32Guard tf32;
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    const auto q = wrap(query, device);
    const auto k = wrap(key, device);
    const auto v = wrap(value, device);
    auto destination = wrap(output, device, output.ndim() == 3 ? q.sizes() : at::IntArrayRef{});
    if (destination.sizes() != q.sizes() || v.sizes() != k.sizes() || q.size(0) != k.size(0) ||
        q.size(2) != k.size(2) || q.size(3) != k.size(3)) {
        throw std::invalid_argument("Kandinsky 5 attention tensor shapes disagree");
    }
    destination.copy_(
        at::scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            .transpose(1, 2));
}

void masked_attention(View query, View key, View value, View mask, View output) {
    const int device = query.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    at::NoTF32Guard tf32;
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    const auto q = wrap(query, device);
    const auto k = wrap(key, device);
    const auto v = wrap(value, device);
    auto destination = wrap(output, device);
    const auto dtype = mask.dtype();
    const auto dims = mask.shape();
    if (mask.ndim() != 4 || dtype.code != kDLInt || dtype.bits != 32 || dtype.lanes != 1 ||
        mask.device().device_type != kDLCUDA || mask.device().device_id != device ||
        !mask.IsContiguous() || !mask.data_ptr() || mask.byte_offset() || dims[0] != q.size(0) ||
        dims[1] != 1 || dims[2] != 1 || dims[3] != k.size(1) || destination.sizes() != q.sizes() ||
        k.sizes() != v.sizes() || q.size(0) != k.size(0) || q.size(2) != k.size(2) ||
        q.size(3) != k.size(3)) {
        throw std::invalid_argument("Kandinsky 5 masked attention tensor shapes disagree");
    }
    const auto keep = at::from_blob(mask.data_ptr(), {dims[0], dims[1], dims[2], dims[3]},
                                    q.options().dtype(at::kInt))
                          .to(at::kBool);
    destination.copy_(at::scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                       v.transpose(1, 2), keep)
                          .transpose(1, 2));
}

void rms_norm(View input, View weight, View output) {
    const int device = input.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto source = wrap(input, device);
    auto destination = wrap(output, device);
    const auto dtype = weight.dtype();
    const auto width = source.size(-1);
    if (weight.ndim() != 1 || weight.shape()[0] != width || !weight.data_ptr() ||
        weight.byte_offset() || weight.device().device_type != kDLCUDA ||
        weight.device().device_id != device || dtype.code != kDLFloat || dtype.bits != 32 ||
        dtype.lanes != 1 || !weight.IsContiguous() || source.sizes() != destination.sizes()) {
        throw std::invalid_argument("Kandinsky 5 RMS norm tensor shapes disagree");
    }
    auto scale = at::from_blob(weight.data_ptr(), {width}, source.options());
    destination.copy_(at::rms_norm(source, {width}, scale, std::nullopt));
}

at::Tensor fp32_tensor(View view, int device) {
    const auto dtype = view.dtype();
    if (view.device().device_type != kDLCUDA || view.device().device_id != device ||
        dtype.code != kDLFloat || dtype.bits != 32 || dtype.lanes != 1 || !view.IsContiguous() ||
        !view.data_ptr() || view.byte_offset() != 0) {
        throw std::invalid_argument("Kandinsky 5 normalization requires contiguous FP32 tensors");
    }
    std::vector<int64_t> shape;
    for (int axis = 0; axis < view.ndim(); ++axis)
        shape.push_back(view.shape()[axis]);
    return at::from_blob(view.data_ptr(), shape,
                         at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device));
}

void layer_norm(View input, View weight, View bias, View output, double epsilon) {
    const int device = input.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto source = fp32_tensor(input, device);
    auto scale = fp32_tensor(weight, device);
    auto shift = fp32_tensor(bias, device);
    auto destination = fp32_tensor(output, device);
    const auto width = source.size(-1);
    if (scale.numel() != width || shift.numel() != width || source.sizes() != destination.sizes())
        throw std::invalid_argument("Kandinsky 5 layer norm tensor shapes disagree");
    destination.copy_(
        at::layer_norm(source, {width}, scale.reshape({width}), shift.reshape({width}), epsilon));
}

void linear(View input, View weight, View bias, View output) {
    const int device = input.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    at::NoTF32Guard tf32;
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto source = fp32_tensor(input, device);
    auto matrix = fp32_tensor(weight, device);
    auto shift = fp32_tensor(bias, device);
    auto destination = fp32_tensor(output, device);
    if (matrix.dim() != 2 || source.size(-1) != matrix.size(-1) ||
        destination.size(-1) != matrix.size(0) || shift.numel() != matrix.size(0))
        throw std::invalid_argument("Kandinsky 5 linear tensor shapes disagree");
    destination.copy_(at::linear(source, matrix, shift.reshape({matrix.size(0)})));
}

void separate_mul_add(View a, View b, View c, View output) {
    const int device = a.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto destination = fp32_tensor(output, device);
    destination.copy_(
        fp32_tensor(a, device).mul(fp32_tensor(b, device)).add(fp32_tensor(c, device)));
}

void source_activation(View a, View output, int64_t kind) {
    const int device = a.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto input = fp32_tensor(a, device);
    auto destination = fp32_tensor(output, device);
    destination.copy_(kind == 0 ? at::silu(input) : at::gelu(input));
}

void unbiased_linear(View input, View weight, View output) {
    const int device = input.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    at::NoTF32Guard tf32;
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto source = fp32_tensor(input, device);
    auto matrix = fp32_tensor(weight, device);
    auto destination = fp32_tensor(output, device);
    destination.copy_(at::linear(source, matrix));
}

void causal_attention(View query, View key, View value, View output) {
    const auto device = query.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    at::NoTF32Guard tf32;
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto q = wrap(query, device);
    auto k = wrap(key, device);
    auto v = wrap(value, device);
    auto destination = wrap(output, device);
    destination.copy_(at::scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                       v.transpose(1, 2), std::nullopt, 0.0, true)
                          .transpose(1, 2));
}

void quick_gelu(View input, View output) {
    const auto device = input.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    auto source = fp32_tensor(input, device);
    auto destination = fp32_tensor(output, device);
    destination.copy_(source.mul(source.mul(1.702).sigmoid()));
}

void qwen_rms(View input, View weight, View output, double epsilon) {
    const auto device = input.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    const auto hidden = fp32_tensor(input, device);
    const auto scale = fp32_tensor(weight, device);
    auto destination = fp32_tensor(output, device);
    const auto variance = hidden.pow(2).mean(-1, true);
    destination.copy_(scale.mul(hidden.mul(variance.add(epsilon).rsqrt())));
}

void qwen_attention(View query, View key, View value, View cos, View sin, View output) {
    const auto device = query.device().device_id;
    const auto stream = reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
    c10::InferenceMode inference;
    c10::impl::ExcludeDispatchKeyGuard autocast{c10::DispatchKey::AutocastCUDA};
    at::NoTF32Guard tf32;
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, device));
    const auto cosine = fp32_tensor(cos, device);
    const auto sine = fp32_tensor(sin, device);
    auto rotate = [&](const at::Tensor& input) {
        const auto half = input.size(-1) / 2;
        const auto first = input.slice(-1, 0, half);
        const auto second = input.slice(-1, half, input.size(-1)).neg();
        return input.mul(cosine).add(at::cat({second, first}, -1).mul(sine));
    };
    const auto q = rotate(wrap(query, device).transpose(1, 2));
    const auto k = rotate(wrap(key, device).transpose(1, 2));
    const auto v = wrap(value, device).transpose(1, 2);
    auto destination = wrap(output, device);
    destination.copy_(
        at::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0, true, std::nullopt, true)
            .transpose(1, 2)
            .contiguous());
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_attention, attention);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_masked_attention, masked_attention);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_rms_norm, rms_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_layer_norm, layer_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_linear, linear);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_separate_mul_add, separate_mul_add);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_activation, source_activation);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_unbiased_linear, unbiased_linear);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_causal_attention, causal_attention);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_quick_gelu, quick_gelu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_qwen_rms, qwen_rms);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(kandinsky5_qwen_attention, qwen_attention);
