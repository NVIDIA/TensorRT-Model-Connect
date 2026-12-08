/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama4/runtime/kv_cache.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace trtmc::llama4 {
namespace {

constexpr std::int32_t kActiveRowBucket = 32;

std::string layer_name(const char* stem, std::int32_t layer) {
    return std::string(stem) + "_" + std::to_string(layer);
}

void require_scalar_input(const ITrtModule& module, const std::string& name) {
    if (!module.has_input(name) || module.tensor_dtype(name) != DType::kInt32 ||
        module.tensor_shape(name) != std::vector<std::int64_t>{1}) {
        throw std::runtime_error("Llama 4 engine input '" + name + "' must be int32 [1]");
    }
}

} // namespace

StageKvCache::StageKvCache(std::int32_t start_layer, std::int32_t end_layer,
                           std::int32_t num_kv_heads, std::int32_t head_dim, std::int32_t capacity,
                           DType dtype, cudaStream_t stream)
    : start_layer_(start_layer), end_layer_(end_layer), num_kv_heads_(num_kv_heads),
      head_dim_(head_dim), capacity_(capacity), dtype_(dtype) {
    if (start_layer < 0 || end_layer <= start_layer || num_kv_heads <= 0 || head_dim <= 0 ||
        capacity <= 0)
        throw std::invalid_argument("Llama 4 KV cache dimensions must be positive");
    const std::vector<std::int64_t> shape{1, num_kv_heads, capacity, head_dim};
    const auto count = static_cast<std::size_t>(end_layer - start_layer);
    keys_.reserve(count);
    values_.reserve(count);
    for (std::int32_t layer = start_layer; layer < end_layer; ++layer) {
        keys_.emplace_back(shape, dtype, stream);
        values_.emplace_back(shape, dtype, stream);
    }
}

bool StageKvCache::ok() const {
    return std::all_of(keys_.begin(), keys_.end(), [](const auto& t) { return t.ok(); }) &&
           std::all_of(values_.begin(), values_.end(), [](const auto& t) { return t.ok(); });
}

void StageKvCache::bind(ITrtModule& module) const {
    require_scalar_input(module, "cache_write_indices");
    require_scalar_input(module, "key_value_lengths");
    if (!module.has_input("key_positions") || module.tensor_dtype("key_positions") != DType::kInt32)
        throw std::runtime_error("Llama 4 engine input 'key_positions' must be int32 [R]");
    const std::vector<std::int64_t> shape{1, num_kv_heads_, capacity_, head_dim_};
    for (std::int32_t layer = start_layer_; layer < end_layer_; ++layer) {
        const auto idx = static_cast<std::size_t>(layer - start_layer_);
        for (const auto& [stem, present, storage] :
             {std::tuple{"cache_k", "present_k", &keys_[idx]},
              std::tuple{"cache_v", "present_v", &values_[idx]}}) {
            const auto cache_name = layer_name(stem, layer);
            const auto present_name = layer_name(present, layer);
            if (!module.has_input(cache_name) || !module.has_output(present_name) ||
                module.tensor_shape(cache_name) != shape ||
                module.tensor_shape(present_name) != shape ||
                module.tensor_dtype(cache_name) != dtype_ ||
                module.tensor_dtype(present_name) != dtype_) {
                throw std::runtime_error("Llama 4 engine KV cache mismatch on layer " +
                                         std::to_string(layer));
            }
            auto* data = const_cast<void*>(storage->data());
            module.bind_external(cache_name, data);
            if (module.device_ptr(cache_name) != data || module.device_ptr(present_name) != data)
                throw std::runtime_error("Llama 4 engine did not alias KV cache in place");
        }
    }
}

KvCursor::KvCursor(std::int32_t capacity)
    : capacity_(capacity), key_positions_(static_cast<std::size_t>(capacity)) {
    if (capacity <= 0)
        throw std::invalid_argument("Llama 4 KV capacity must be positive");
    std::iota(key_positions_.begin(), key_positions_.end(), 0);
}

std::int32_t KvCursor::active_rows(std::int32_t valid_rows) const {
    if (valid_rows <= 0 || valid_rows > capacity_)
        throw std::invalid_argument("Llama 4 active KV rows out of bounds");
    const auto rounded = (static_cast<std::int64_t>(valid_rows) + kActiveRowBucket - 1) /
                         kActiveRowBucket * kActiveRowBucket;
    return static_cast<std::int32_t>(std::min<std::int64_t>(rounded, capacity_));
}

void KvCursor::prepare(TensorMap& inputs, std::int32_t tokens) {
    if (tokens <= 0 || tokens > capacity_ - length_)
        throw std::invalid_argument("Llama 4 sequence exceeds KV cache capacity");
    write_index_ = length_;
    valid_rows_ = length_ + tokens;
    positions_.resize(static_cast<std::size_t>(tokens));
    std::iota(positions_.begin(), positions_.end(), length_);
    inputs["position_id"] = Tensor{positions_.data(), {tokens}, DType::kInt32};
    inputs["cache_write_indices"] = Tensor{&write_index_, {1}, DType::kInt32};
    inputs["key_value_lengths"] = Tensor{&valid_rows_, {1}, DType::kInt32};
    inputs["key_positions"] =
        Tensor{key_positions_.data(), {active_rows(valid_rows_)}, DType::kInt32};
}

void KvCursor::commit(std::int32_t tokens) {
    if (tokens <= 0 || length_ + tokens != valid_rows_)
        throw std::logic_error("Llama 4 KV cache commit does not match prepared step");
    length_ = valid_rows_;
}

} // namespace trtmc::llama4
