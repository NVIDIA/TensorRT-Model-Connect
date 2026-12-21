/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aria/runtime/state.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace trtmc::aria {
namespace {

constexpr float kMaskedScore = -std::numeric_limits<float>::infinity();

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Aria CUDA ") + what + ": " +
                                 cudaGetErrorString(status));
}

} // namespace

DecoderState::DecoderState(const StateGeometry& geometry, cudaStream_t stream)
    : geometry_(geometry), stream_(stream) {
    if (geometry_.capacity < 1 || geometry_.num_layers < 1 || geometry_.kv_width < 1)
        throw std::invalid_argument("Aria decoder state geometry is invalid");
    cache_k_.reserve(static_cast<std::size_t>(geometry_.num_layers));
    cache_v_.reserve(static_cast<std::size_t>(geometry_.num_layers));
    present_k_.reserve(static_cast<std::size_t>(geometry_.num_layers));
    present_v_.reserve(static_cast<std::size_t>(geometry_.num_layers));
    for (int32_t i = 0; i < geometry_.num_layers; ++i) {
        cache_k_.push_back(DeviceTensor::zeros({geometry_.capacity, geometry_.kv_width},
                                               geometry_.cache_dtype, stream_));
        cache_v_.push_back(DeviceTensor::zeros({geometry_.capacity, geometry_.kv_width},
                                               geometry_.cache_dtype, stream_));
        present_k_.emplace_back(std::vector<int64_t>{1, geometry_.kv_width}, geometry_.cache_dtype,
                                stream_);
        present_v_.emplace_back(std::vector<int64_t>{1, geometry_.kv_width}, geometry_.cache_dtype,
                                stream_);
    }
    for (const auto* group : {&cache_k_, &cache_v_, &present_k_, &present_v_}) {
        for (const auto& tensor : *group) {
            if (!tensor.ok())
                throw std::runtime_error("Aria failed to allocate decoder KV cache");
        }
    }
    mask_.assign(static_cast<std::size_t>(geometry_.capacity) + 1U, kMaskedScore);
}

void DecoderState::bind(ITrtModule& module) {
    auto require = [&](const std::string& name, std::vector<int64_t> shape, DType dtype,
                       bool is_input) {
        if (!(is_input ? module.has_input(name) : module.has_output(name)) ||
            module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape) {
            throw std::runtime_error("Aria decoder tensor disagrees with runtime.json: " + name);
        }
    };
    for (int32_t i = 0; i < geometry_.num_layers; ++i) {
        const std::string idx = std::to_string(i);
        require("cache_k_" + idx, {geometry_.capacity, geometry_.kv_width}, geometry_.cache_dtype,
                true);
        require("cache_v_" + idx, {geometry_.capacity, geometry_.kv_width}, geometry_.cache_dtype,
                true);
        require("present_k_" + idx, {1, geometry_.kv_width}, geometry_.cache_dtype, false);
        require("present_v_" + idx, {1, geometry_.kv_width}, geometry_.cache_dtype, false);
        const auto u = static_cast<std::size_t>(i);
        module.bind_external("cache_k_" + idx, cache_k_[u].data());
        module.bind_external("cache_v_" + idx, cache_v_[u].data());
        module.bind_external("present_k_" + idx, present_k_[u].data());
        module.bind_external("present_v_" + idx, present_v_[u].data());
    }
    require("attention_mask", {1, static_cast<int64_t>(geometry_.capacity) + 1}, DType::kFloat32,
            true);
}

void DecoderState::reset() {
    position_ = 0;
    for (auto* group : {&cache_k_, &cache_v_}) {
        for (auto& tensor : *group)
            check_cuda(cudaMemsetAsync(tensor.data(), 0, tensor.nbytes(), stream_), "KV reset");
    }
    std::fill(mask_.begin(), mask_.end(), kMaskedScore);
    check_cuda(cudaStreamSynchronize(stream_), "KV reset sync");
}

void DecoderState::prepare(TensorMap& inputs) {
    if (position_ >= geometry_.capacity)
        throw std::invalid_argument("Aria sequence exceeds decoder capacity");
    position_input_ = position_;
    mask_.back() = 0.0F;
    inputs["position_id"] = Tensor{&position_input_, {1}, DType::kInt32};
    inputs["attention_mask"] =
        Tensor{mask_.data(), {1, static_cast<int64_t>(mask_.size())}, DType::kFloat32};
}

void DecoderState::advance() {
    const std::size_t row_bytes =
        static_cast<std::size_t>(geometry_.kv_width) * dtype_size(geometry_.cache_dtype);
    const std::size_t offset = static_cast<std::size_t>(position_) * row_bytes;
    for (std::size_t i = 0; i < cache_k_.size(); ++i) {
        check_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(cache_k_[i].data()) + offset,
                                   present_k_[i].data(), row_bytes, cudaMemcpyDeviceToDevice,
                                   stream_),
                   "KV commit k");
        check_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(cache_v_[i].data()) + offset,
                                   present_v_[i].data(), row_bytes, cudaMemcpyDeviceToDevice,
                                   stream_),
                   "KV commit v");
    }
    mask_[static_cast<std::size_t>(position_)] = 0.0F;
    ++position_;
}

} // namespace trtmc::aria
