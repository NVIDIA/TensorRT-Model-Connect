/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/nanbeige/runtime/kv_cache.h"

#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace trtmc::nanbeige {
namespace {

constexpr std::int32_t kActiveRowBucket = 32;

std::string layer_name(const char* stem, std::int32_t index) {
    return std::string(stem) + "_" + std::to_string(index);
}

void require_scalar_input(const ITrtModule& module, const std::string& name) {
    if (!module.has_input(name) || module.tensor_dtype(name) != DType::kInt32 ||
        module.tensor_shape(name) != std::vector<std::int64_t>{1}) {
        throw std::runtime_error("Nanbeige engine input '" + name + "' must be int32 [1]");
    }
}

} // namespace

KvCache::KvCache(std::int32_t kv_layers, std::int32_t kv_heads, std::int32_t head_dim,
                 std::int32_t capacity, cudaStream_t stream)
    : kv_layers_(kv_layers), kv_heads_(kv_heads), head_dim_(head_dim), capacity_(capacity),
      key_positions_(static_cast<std::size_t>(capacity)) {
    if (kv_layers <= 0 || kv_heads <= 0 || head_dim <= 0 || capacity <= 0)
        throw std::invalid_argument("Nanbeige KV cache dimensions must be positive");
    std::iota(key_positions_.begin(), key_positions_.end(), 0);

    const std::vector<std::int64_t> kv_shape{1, kv_heads, capacity, head_dim};
    keys_.reserve(static_cast<std::size_t>(kv_layers));
    values_.reserve(static_cast<std::size_t>(kv_layers));
    for (std::int32_t l = 0; l < kv_layers; ++l) {
        keys_.emplace_back(kv_shape, DType::kBFloat16, stream);
        values_.emplace_back(kv_shape, DType::kBFloat16, stream);
    }
}

bool KvCache::ok() const {
    auto all_ok = [](const std::vector<DeviceTensor>& vec) {
        return std::all_of(vec.begin(), vec.end(), [](const auto& t) { return t.ok(); });
    };
    return all_ok(keys_) && all_ok(values_);
}

void KvCache::bind(ITrtModule& module) const {
    require_scalar_input(module, "cache_write_indices");
    require_scalar_input(module, "key_value_lengths");
    if (!module.has_input("key_positions") || module.tensor_dtype("key_positions") != DType::kInt32)
        throw std::runtime_error("Nanbeige engine input 'key_positions' must be int32 [R]");

    const std::vector<std::int64_t> kv_shape{1, kv_heads_, capacity_, head_dim_};
    for (std::int32_t l = 0; l < kv_layers_; ++l) {
        const auto idx = static_cast<std::size_t>(l);
        for (const auto& [stem, present, storage] :
             {std::tuple{"cache_k", "present_k", &keys_[idx]},
              std::tuple{"cache_v", "present_v", &values_[idx]}}) {
            const auto cache_name = layer_name(stem, l);
            const auto present_name = layer_name(present, l);
            if (!module.has_input(cache_name) || !module.has_output(present_name) ||
                module.tensor_shape(cache_name) != kv_shape ||
                module.tensor_shape(present_name) != kv_shape ||
                module.tensor_dtype(cache_name) != DType::kBFloat16 ||
                module.tensor_dtype(present_name) != DType::kBFloat16) {
                throw std::runtime_error("Nanbeige engine has invalid KV cache tensor for layer " +
                                         std::to_string(l));
            }
            auto* data = const_cast<void*>(storage->data());
            module.bind_external(cache_name, data);
            if (module.device_ptr(cache_name) != data || module.device_ptr(present_name) != data)
                throw std::runtime_error("Nanbeige engine did not alias the KV cache in place");
        }
    }
}

void KvCache::reset() {
    length_ = 0;
    write_index_ = 0;
    valid_rows_ = 0;
    valid_ = true;
}

std::int32_t KvCache::active_rows(std::int32_t valid_rows) const {
    if (valid_rows <= 0 || valid_rows > capacity_)
        throw std::invalid_argument("Nanbeige active KV rows must be within cache capacity");
    const auto rounded = (static_cast<std::int64_t>(valid_rows) + kActiveRowBucket - 1) /
                         kActiveRowBucket * kActiveRowBucket;
    return static_cast<std::int32_t>(std::min<std::int64_t>(rounded, capacity_));
}

void KvCache::prepare(TensorMap& inputs, std::int32_t tokens) {
    if (!valid_)
        throw std::logic_error("Nanbeige KV cache must be reset before use");
    if (tokens <= 0 || tokens > capacity_ - length_)
        throw std::invalid_argument("Nanbeige sequence exceeds bundle sequence capacity");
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

void KvCache::commit(std::int32_t tokens) {
    if (!valid_)
        throw std::logic_error("Nanbeige KV cache must be reset before commit");
    if (tokens <= 0 || length_ + tokens != valid_rows_)
        throw std::logic_error("Nanbeige KV commit does not match prepared step");
    length_ = valid_rows_;
}

} // namespace trtmc::nanbeige
