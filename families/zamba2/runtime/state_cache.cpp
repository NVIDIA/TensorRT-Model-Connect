/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zamba2/runtime/state_cache.h"

#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cuda_runtime_api.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace trtmc::zamba2 {
namespace {

constexpr std::int32_t kActiveRowBucket = 32;

std::string layer_name(const char* stem, std::int32_t index) {
    return std::string(stem) + "_" + std::to_string(index);
}

void require_scalar_input(const ITrtModule& module, const std::string& name) {
    if (!module.has_input(name) || module.tensor_dtype(name) != DType::kInt32 ||
        module.tensor_shape(name) != std::vector<std::int64_t>{1}) {
        throw std::runtime_error("Zamba2 engine input '" + name + "' must be int32 [1]");
    }
}

void check_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Zamba2 CUDA error in ") + op + ": " +
                                 cudaGetErrorString(err));
    }
}

} // namespace

StateCache::StateCache(std::int32_t layers, std::int32_t hybrid_layers, std::int32_t kv_heads,
                       std::int32_t head_dim, std::int32_t conv_dim, std::int32_t d_conv,
                       std::int32_t mamba_heads, std::int32_t mamba_headdim, std::int32_t d_state,
                       std::int32_t capacity, cudaStream_t stream)
    : layers_(layers), hybrid_layers_(hybrid_layers), kv_heads_(kv_heads), head_dim_(head_dim),
      conv_dim_(conv_dim), d_conv_(d_conv), mamba_heads_(mamba_heads),
      mamba_headdim_(mamba_headdim), d_state_(d_state), capacity_(capacity), stream_(stream),
      key_positions_(static_cast<std::size_t>(capacity)) {
    if (layers <= 0 || hybrid_layers <= 0 || kv_heads <= 0 || head_dim <= 0 || conv_dim <= 0 ||
        d_conv <= 0 || mamba_heads <= 0 || mamba_headdim <= 0 || d_state <= 0 || capacity <= 0)
        throw std::invalid_argument("Zamba2 state cache dimensions must be positive");
    std::iota(key_positions_.begin(), key_positions_.end(), 0);

    const std::vector<std::int64_t> kv_shape{1, kv_heads, capacity, head_dim};
    keys_.reserve(static_cast<std::size_t>(hybrid_layers));
    values_.reserve(static_cast<std::size_t>(hybrid_layers));
    for (std::int32_t h = 0; h < hybrid_layers; ++h) {
        keys_.emplace_back(kv_shape, DType::kBFloat16, stream);
        values_.emplace_back(kv_shape, DType::kBFloat16, stream);
    }

    const std::vector<std::int64_t> conv_shape{conv_dim, d_conv};
    const std::vector<std::int64_t> ssm_shape{mamba_heads, mamba_headdim, d_state};
    conv_in_.reserve(static_cast<std::size_t>(layers));
    conv_out_.reserve(static_cast<std::size_t>(layers));
    ssm_in_.reserve(static_cast<std::size_t>(layers));
    ssm_out_.reserve(static_cast<std::size_t>(layers));
    for (std::int32_t l = 0; l < layers; ++l) {
        conv_in_.emplace_back(conv_shape, DType::kBFloat16, stream);
        conv_out_.emplace_back(conv_shape, DType::kBFloat16, stream);
        ssm_in_.emplace_back(ssm_shape, DType::kFloat32, stream);
        ssm_out_.emplace_back(ssm_shape, DType::kFloat32, stream);
    }
}

bool StateCache::ok() const {
    auto all_ok = [](const std::vector<DeviceTensor>& vec) {
        return std::all_of(vec.begin(), vec.end(), [](const auto& t) { return t.ok(); });
    };
    return all_ok(keys_) && all_ok(values_) && all_ok(conv_in_) && all_ok(conv_out_) &&
           all_ok(ssm_in_) && all_ok(ssm_out_);
}

void StateCache::bind(ITrtModule& module) const {
    require_scalar_input(module, "cache_write_indices");
    require_scalar_input(module, "key_value_lengths");
    if (!module.has_input("key_positions") || module.tensor_dtype("key_positions") != DType::kInt32)
        throw std::runtime_error("Zamba2 engine input 'key_positions' must be int32 [R]");

    const std::vector<std::int64_t> kv_shape{1, kv_heads_, capacity_, head_dim_};
    for (std::int32_t h = 0; h < hybrid_layers_; ++h) {
        const auto idx = static_cast<std::size_t>(h);
        for (const auto& [stem, present, storage] :
             {std::tuple{"cache_k", "present_k", &keys_[idx]},
              std::tuple{"cache_v", "present_v", &values_[idx]}}) {
            const auto cache_name = layer_name(stem, h);
            const auto present_name = layer_name(present, h);
            if (!module.has_input(cache_name) || !module.has_output(present_name) ||
                module.tensor_shape(cache_name) != kv_shape ||
                module.tensor_shape(present_name) != kv_shape ||
                module.tensor_dtype(cache_name) != DType::kBFloat16 ||
                module.tensor_dtype(present_name) != DType::kBFloat16) {
                throw std::runtime_error("Zamba2 engine has invalid KV cache tensor for hybrid " +
                                         std::to_string(h));
            }
            auto* data = const_cast<void*>(storage->data());
            module.bind_external(cache_name, data);
            if (module.device_ptr(cache_name) != data || module.device_ptr(present_name) != data)
                throw std::runtime_error("Zamba2 engine did not alias the KV cache in place");
        }
    }

    const std::vector<std::int64_t> conv_shape{conv_dim_, d_conv_};
    const std::vector<std::int64_t> ssm_shape{mamba_heads_, mamba_headdim_, d_state_};
    for (std::int32_t l = 0; l < layers_; ++l) {
        const auto idx = static_cast<std::size_t>(l);
        const auto conv_in_name = layer_name("conv_state", l);
        const auto conv_out_name = layer_name("present_conv", l);
        if (!module.has_input(conv_in_name) || !module.has_output(conv_out_name) ||
            module.tensor_shape(conv_in_name) != conv_shape ||
            module.tensor_shape(conv_out_name) != conv_shape ||
            module.tensor_dtype(conv_in_name) != DType::kBFloat16 ||
            module.tensor_dtype(conv_out_name) != DType::kBFloat16) {
            throw std::runtime_error("Zamba2 engine has invalid conv state tensor for layer " +
                                     std::to_string(l));
        }
        module.bind_external(conv_in_name, const_cast<void*>(conv_in_[idx].data()));
        module.bind_external(conv_out_name, const_cast<void*>(conv_out_[idx].data()));

        const auto ssm_in_name = layer_name("ssm_state", l);
        const auto ssm_out_name = layer_name("present_ssm", l);
        if (!module.has_input(ssm_in_name) || !module.has_output(ssm_out_name) ||
            module.tensor_shape(ssm_in_name) != ssm_shape ||
            module.tensor_shape(ssm_out_name) != ssm_shape ||
            module.tensor_dtype(ssm_in_name) != DType::kFloat32 ||
            module.tensor_dtype(ssm_out_name) != DType::kFloat32) {
            throw std::runtime_error("Zamba2 engine has invalid SSM state tensor for layer " +
                                     std::to_string(l));
        }
        module.bind_external(ssm_in_name, const_cast<void*>(ssm_in_[idx].data()));
        module.bind_external(ssm_out_name, const_cast<void*>(ssm_out_[idx].data()));
    }
}

void StateCache::reset() {
    valid_ = false;
    length_ = 0;
    write_index_ = 0;
    valid_rows_ = 0;
    auto checked_memset = [&](DeviceTensor& buf, const char* what) {
        const cudaError_t err = cudaMemsetAsync(buf.data(), 0, buf.nbytes(), stream_);
        if (err != cudaSuccess) {
            (void)cudaStreamSynchronize(stream_);
            check_cuda(err, what);
        }
    };
    for (std::int32_t l = 0; l < layers_; ++l) {
        const auto idx = static_cast<std::size_t>(l);
        checked_memset(conv_in_[idx], "memset conv_in");
        checked_memset(conv_out_[idx], "memset conv_out");
        checked_memset(ssm_in_[idx], "memset ssm_in");
        checked_memset(ssm_out_[idx], "memset ssm_out");
    }
    check_cuda(cudaStreamSynchronize(stream_), "sync reset");
    valid_ = true;
}

std::int32_t StateCache::active_rows(std::int32_t valid_rows) const {
    if (valid_rows <= 0 || valid_rows > capacity_)
        throw std::invalid_argument("Zamba2 active KV rows must be within cache capacity");
    const auto rounded = (static_cast<std::int64_t>(valid_rows) + kActiveRowBucket - 1) /
                         kActiveRowBucket * kActiveRowBucket;
    return static_cast<std::int32_t>(std::min<std::int64_t>(rounded, capacity_));
}

void StateCache::prepare(TensorMap& inputs, std::int32_t tokens) {
    if (!valid_)
        throw std::logic_error("Zamba2 state cache must be reset before use");
    if (tokens <= 0 || tokens > capacity_ - length_)
        throw std::invalid_argument("Zamba2 sequence exceeds bundle sequence capacity");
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

void StateCache::commit(std::int32_t tokens) {
    if (!valid_)
        throw std::logic_error("Zamba2 state cache must be reset before commit");
    if (tokens <= 0 || length_ + tokens != valid_rows_)
        throw std::logic_error("Zamba2 state commit does not match prepared step");
    for (std::int32_t l = 0; l < layers_; ++l) {
        const auto idx = static_cast<std::size_t>(l);
        if (!conv_in_[idx].copy_from(conv_out_[idx]) || !ssm_in_[idx].copy_from(ssm_out_[idx])) {
            valid_ = false;
            (void)cudaStreamSynchronize(stream_);
            throw std::runtime_error("Zamba2 recurrent state copy failed for layer " +
                                     std::to_string(l));
        }
    }
    length_ = valid_rows_;
}

} // namespace trtmc::zamba2
