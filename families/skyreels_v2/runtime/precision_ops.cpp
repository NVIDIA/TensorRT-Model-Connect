/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/precision_kernels.h"
#include "trtmc/byok.h"

#include <cstdio>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <string>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

extern "C" const char* trtmc_skyreels_register_precision_kernels() noexcept;

namespace trtmc::skyreels_v2 {
namespace {

using tvm::ffi::TensorView;

constexpr int64_t kHeads = 40;
constexpr int64_t kHeadWidth = 128;
constexpr int64_t kSoftmaxWidth = 512;
constexpr DLDataType kFloat32{kDLFloat, 32, 1};
constexpr DLDataType kBFloat16{kDLBfloat, 16, 1};

void require_tensor(TensorView tensor, DLDataType dtype, int device, int rank) {
    const auto actual = tensor.dtype();
    if (tensor.device().device_type != kDLCUDA || tensor.device().device_id != device ||
        tensor.ndim() != rank || !tensor.IsContiguous() || actual.code != dtype.code ||
        actual.bits != dtype.bits || actual.lanes != dtype.lanes) {
        TVM_FFI_THROW(ValueError) << "Invalid SkyReels V2 precision tensor";
    }
}

void require_same_shape(TensorView input, TensorView output) {
    for (int axis = 0; axis < input.ndim(); ++axis) {
        if (input.size(axis) != output.size(axis))
            TVM_FFI_THROW(ValueError) << "SkyReels V2 input and output shapes differ";
    }
}

void* address(TensorView tensor) {
    return static_cast<char*>(tensor.data_ptr()) + tensor.byte_offset();
}

cudaStream_t stream_for(int device) {
    return reinterpret_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
}

void softmax(TensorView scores, TensorView output) {
    const int device = scores.device().device_id;
    require_tensor(scores, kFloat32, device, 4);
    require_tensor(output, kBFloat16, device, 4);
    require_same_shape(scores, output);
    if (scores.size(3) != kSoftmaxWidth || scores.numel() <= 0 ||
        scores.numel() / kSoftmaxWidth > std::numeric_limits<int>::max())
        TVM_FFI_THROW(ValueError) << "Invalid SkyReels UMT5 attention shape";
    const auto rows = static_cast<int>(scores.numel() / kSoftmaxWidth);
    if (launch_softmax(address(scores), address(output), rows, stream_for(device)) != 0)
        TVM_FFI_THROW(RuntimeError) << "SkyReels UMT5 softmax launch failed";
}

void rotary(TensorView input, TensorView cosine, TensorView sine, TensorView output) {
    const int device = input.device().device_id;
    require_tensor(input, kBFloat16, device, 4);
    require_tensor(output, kBFloat16, device, 4);
    require_same_shape(input, output);
    if (input.size(0) != 1 || input.size(1) <= 0 || input.size(2) <= 0 || input.size(3) <= 0 ||
        input.size(3) % 2 != 0)
        TVM_FFI_THROW(ValueError) << "Invalid SkyReels V2 rotary input shape";
    for (auto table : {cosine, sine}) {
        require_tensor(table, kFloat32, device, 3);
        if (table.size(0) != 1 || table.size(1) != input.size(2) ||
            table.size(2) != input.size(3) / 2)
            TVM_FFI_THROW(ValueError) << "Invalid SkyReels V2 rotary table shape";
    }
    if (launch_rotation(address(input), address(cosine), address(sine), address(output),
                        input.size(1), input.size(2), input.size(3), stream_for(device)) != 0)
        TVM_FFI_THROW(RuntimeError) << "SkyReels V2 rotary launch failed";
}

void add_patch_bias(TensorView convolution, TensorView bias, TensorView output) {
    const int device = convolution.device().device_id;
    require_tensor(convolution, kBFloat16, device, 2);
    require_tensor(bias, kBFloat16, device, 2);
    require_tensor(output, kBFloat16, device, 2);
    require_same_shape(convolution, output);
    if (bias.size(0) != 1 || bias.size(1) != convolution.size(1))
        TVM_FFI_THROW(ValueError) << "Invalid SkyReels V2 patch bias shape";
    if (launch_patch_bias(address(convolution), address(bias), address(output), convolution.numel(),
                          convolution.size(1), stream_for(device)) != 0)
        TVM_FFI_THROW(RuntimeError) << "SkyReels V2 patch bias launch failed";
}

void attention(TensorView query, TensorView key, TensorView value, TensorView workspace,
               TensorView output) {
    const int device = query.device().device_id;
    for (auto tensor : {query, key, value, output}) {
        require_tensor(tensor, kBFloat16, device, 4);
        if (tensor.size(0) != 1 || tensor.size(1) != kHeads || tensor.size(2) <= 0 ||
            tensor.size(3) != kHeadWidth)
            TVM_FFI_THROW(ValueError) << "Invalid SkyReels V2 attention tensor shape";
    }
    require_tensor(workspace, DLDataType{kDLUInt, 8, 1}, device, 1);
    require_same_shape(query, output);
    require_same_shape(key, value);
    int active_device = -1;
    if (cudaGetDevice(&active_device) != cudaSuccess || active_device != device)
        TVM_FFI_THROW(RuntimeError) << "SkyReels V2 attention requires the active CUDA device";
    auto plan = make_attention_plan(kHeads, query.size(2), key.size(2), kHeadWidth);
    if (workspace.numel() < 0 ||
        attention_workspace(*plan) > static_cast<std::size_t>(workspace.numel()))
        TVM_FFI_THROW(RuntimeError) << "SkyReels V2 attention workspace is too small";
    const void* inputs[] = {address(query), address(key), address(value)};
    if (enqueue_attention(*plan, inputs, address(output), address(workspace), stream_for(device)) !=
        0)
        TVM_FFI_THROW(RuntimeError) << "SkyReels V2 attention enqueue failed";
}

} // namespace
} // namespace trtmc::skyreels_v2

TVM_FFI_DLL_EXPORT_TYPED_FUNC(skyreels_softmax, trtmc::skyreels_v2::softmax);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(skyreels_rotary, trtmc::skyreels_v2::rotary);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(skyreels_attention, trtmc::skyreels_v2::attention);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(skyreels_patch_bias, trtmc::skyreels_v2::add_patch_bias);

extern "C" const char* trtmc_skyreels_register_precision_kernels() noexcept {
    static std::once_flag once;
    static thread_local std::string error;
    try {
        std::call_once(once, [] {
            Dl_info location{};
            if (dladdr(reinterpret_cast<const void*>(&trtmc_skyreels_register_precision_kernels),
                       &location) == 0 ||
                !location.dli_fname)
                throw std::runtime_error("Could not locate the SkyReels V2 kernel library");
            trtmc::load_byok_kernel(location.dli_fname, "skyreels_softmax", "skyreels_v2.softmax");
            trtmc::load_byok_kernel(location.dli_fname, "skyreels_rotary", "skyreels_v2.rotary");
            trtmc::load_byok_kernel(location.dli_fname, "skyreels_attention",
                                    "skyreels_v2.attention");
            trtmc::load_byok_kernel(location.dli_fname, "skyreels_patch_bias",
                                    "skyreels_v2.patch_bias");
        });
        return nullptr;
    } catch (const std::exception& exception) {
        try {
            error = exception.what();
            return error.c_str();
        } catch (...) {
            return "SkyReels V2 kernel registration failed";
        }
    } catch (...) {
        return "SkyReels V2 kernel registration failed";
    }
}

extern "C" int64_t trtmc_skyreels_attention_workspace(int64_t queries, int64_t keys) noexcept {
    try {
        if (queries <= 0 || keys <= 0)
            return -1;
        const auto bytes = trtmc::skyreels_v2::attention_workspace(
            *trtmc::skyreels_v2::make_attention_plan(40, queries, keys, 128));
        if (bytes > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
            return -1;
        return static_cast<int64_t>(bytes);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SkyReels V2: %s\n", error.what());
        return -1;
    } catch (...) {
        return -1;
    }
}
