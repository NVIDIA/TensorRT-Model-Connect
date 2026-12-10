/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4_moe/runtime/kv_cache.h"

#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace trtmc::glm4_moe {
namespace {

std::int64_t checked_mul_i64(std::int64_t a, std::int64_t b, const char* context) {
    if (a <= 0 || b <= 0 || a > std::numeric_limits<std::int64_t>::max() / b)
        throw std::invalid_argument(context);
    return a * b;
}

} // namespace

KvCache::KvCache(std::int32_t num_layers, std::int32_t num_kv_heads, std::int32_t head_dim,
                 std::int32_t capacity, DType dtype, cudaStream_t stream)
    : num_layers_(num_layers), num_kv_heads_(num_kv_heads), head_dim_(head_dim),
      capacity_(capacity), dtype_(dtype) {
    if (num_layers <= 0 || num_kv_heads <= 0 || head_dim <= 0 || capacity <= 0)
        throw std::invalid_argument("GLM-4 MoE KV cache dimensions must be positive");
    const auto elems =
        checked_mul_i64(checked_mul_i64(num_kv_heads, capacity, "GLM-4 MoE KV cache size overflow"),
                        head_dim, "GLM-4 MoE KV cache size overflow");
    const auto per_tensor_bytes = checked_mul_i64(elems, 2, "GLM-4 MoE KV cache byte overflow");
    (void)checked_mul_i64(checked_mul_i64(num_layers, 2, "GLM-4 MoE KV cache total overflow"),
                          per_tensor_bytes, "GLM-4 MoE KV cache total overflow");
    const std::vector<int64_t> shape{1, num_kv_heads, capacity, head_dim};
    keys_.reserve(static_cast<std::size_t>(num_layers));
    values_.reserve(static_cast<std::size_t>(num_layers));
    for (std::int32_t layer = 0; layer < num_layers; ++layer) {
        keys_.emplace_back(shape, dtype, stream);
        values_.emplace_back(shape, dtype, stream);
    }
}

bool KvCache::ok() const {
    return std::all_of(keys_.begin(), keys_.end(), [](const auto& t) { return t.ok(); }) &&
           std::all_of(values_.begin(), values_.end(), [](const auto& t) { return t.ok(); });
}

void KvCache::bind_layer(std::int32_t layer, ITrtModule& module) const {
    if (layer < 0 || layer >= num_layers_)
        throw std::out_of_range("GLM-4 MoE KV cache layer index out of range");
    const auto index = static_cast<std::size_t>(layer);
    const std::vector<int64_t> shape{1, num_kv_heads_, capacity_, head_dim_};
    for (const auto& [cache_name, present_name, storage] :
         {std::tuple{"cache_k", "present_k", &keys_[index]},
          std::tuple{"cache_v", "present_v", &values_[index]}}) {
        if (!module.has_input(cache_name) || !module.has_output(present_name) ||
            module.tensor_shape(cache_name) != shape ||
            module.tensor_shape(present_name) != shape ||
            module.tensor_dtype(cache_name) != dtype_ ||
            module.tensor_dtype(present_name) != dtype_) {
            throw std::runtime_error("GLM-4 MoE engine has an invalid KV cache tensor for layer " +
                                     std::to_string(layer));
        }
        auto* data = const_cast<void*>(storage->data());
        module.bind_external(cache_name, data);
        if (module.device_ptr(cache_name) != data || module.device_ptr(present_name) != data) {
            throw std::runtime_error("GLM-4 MoE layer " + std::to_string(layer) +
                                     " did not alias KV cache in place");
        }
    }
}

} // namespace trtmc::glm4_moe
