/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_5/runtime/kv_cache.h"

#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace trtmc {

Qwen35KvCache::Qwen35KvCache(int32_t num_layers, int32_t max_length, int32_t kv_dim,
                             cudaStream_t stream, DType cache_dtype, Qwen35KvCacheNames names,
                             Qwen35KvCacheLayout layout)
    : num_layers_(num_layers), max_length_(max_length), kv_dim_(kv_dim), stream_(stream),
      native_(layout.native), cache_dtype_(cache_dtype),
      cache_element_size_(dtype_size(cache_dtype)), names_(std::move(names)) {
    if (native_) {
        if (layout.num_kv_heads <= 0 || kv_dim % layout.num_kv_heads != 0)
            throw std::runtime_error("Qwen35KvCache: invalid native KV cache layout");
        num_kv_heads_ = layout.num_kv_heads;
        head_dim_ = kv_dim / layout.num_kv_heads;
    }

    // If names were not supplied, generate standard defaults.
    if (names_.cache_k.empty()) {
        names_.cache_k.reserve(static_cast<std::size_t>(num_layers));
        names_.cache_v.reserve(static_cast<std::size_t>(num_layers));
        names_.present_k.reserve(static_cast<std::size_t>(num_layers));
        names_.present_v.reserve(static_cast<std::size_t>(num_layers));
        for (int32_t i = 0; i < num_layers; ++i) {
            std::string suffix = "_" + std::to_string(i);
            names_.cache_k.push_back("cache_k" + suffix);
            names_.cache_v.push_back("cache_v" + suffix);
            names_.present_k.push_back((native_ ? "cache_k_out" : "present_k") + suffix);
            names_.present_v.push_back((native_ ? "cache_v_out" : "present_v") + suffix);
        }
    }

    cache_k_.reserve(static_cast<std::size_t>(num_layers));
    cache_v_.reserve(static_cast<std::size_t>(num_layers));
    present_k_.reserve(static_cast<std::size_t>(num_layers));
    present_v_.reserve(static_cast<std::size_t>(num_layers));

    for (int32_t i = 0; i < num_layers; ++i) {
        const std::vector<int64_t> cache_shape =
            native_ ? std::vector<int64_t>{1, num_kv_heads_, max_length, head_dim_}
                    : std::vector<int64_t>{max_length, kv_dim};
        cache_k_.push_back(DeviceTensor::zeros(cache_shape, cache_dtype_, stream));
        cache_v_.push_back(DeviceTensor::zeros(cache_shape, cache_dtype_, stream));
        if (!native_) {
            present_k_.emplace_back(std::vector<int64_t>{1, kv_dim}, cache_dtype_, stream);
            present_v_.emplace_back(std::vector<int64_t>{1, kv_dim}, cache_dtype_, stream);
        }
    }

    // Pre-allocate mask buffer: [max_length + 1] for dense causal mask.
    if (!native_)
        mask_buf_.resize(static_cast<std::size_t>(max_length) + 1);

    reset();
}

// Masked score constant is model-local.
static constexpr float kMaskedScore = -1.0e4F;

void Qwen35KvCache::write_position_input(TensorMap& inputs, int32_t seq_len) {
    if (!has_position_input_)
        return;
    pos_buf_vec_.resize(static_cast<std::size_t>(seq_len));
    for (int32_t i = 0; i < seq_len; ++i)
        pos_buf_vec_[static_cast<std::size_t>(i)] = position_ + i;
    Tensor pos_t;
    pos_t.data = pos_buf_vec_.data();
    pos_t.shape = {static_cast<int64_t>(seq_len)};
    pos_t.dtype = DType::kInt32;
    inputs[names_.position_id] = pos_t;
}

void Qwen35KvCache::write_batched_mask(TensorMap& inputs, int32_t seq_len) {
    // Batched prefill mask: (seq_len, max_length + seq_len). Columns
    // [0, valid) are visible cache, [valid, max_length) are stale slots,
    // [max_length, max_length+seq_len) are the new tokens — causal so
    // token i sees tokens 0..i.
    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t kv_len = max_length_ + seq_len;
    const std::size_t total = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_len);
    mask_buf_.assign(total, kMaskedScore);
    for (int32_t i = 0; i < seq_len; ++i) {
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(kv_len);
        for (int32_t j = 0; j < valid; ++j)
            mask_buf_[row + static_cast<std::size_t>(j)] = 0.0f;
        for (int32_t j = 0; j <= i; ++j)
            mask_buf_[row + static_cast<std::size_t>(max_length_) + static_cast<std::size_t>(j)] =
                0.0f;
    }
    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {static_cast<int64_t>(seq_len), static_cast<int64_t>(kv_len)};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void Qwen35KvCache::write_bidirectional_mask(TensorMap& inputs, int32_t seq_len) {
    // Diffusion block mask: all valid prefix cache rows are visible, stale cache
    // rows are hidden, and every token in the current block can see every other
    // token in the current block.
    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t kv_len = max_length_ + seq_len;
    const std::size_t total = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_len);
    mask_buf_.assign(total, kMaskedScore);
    for (int32_t i = 0; i < seq_len; ++i) {
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(kv_len);
        for (int32_t j = 0; j < valid; ++j)
            mask_buf_[row + static_cast<std::size_t>(j)] = 0.0f;
        for (int32_t j = 0; j < seq_len; ++j)
            mask_buf_[row + static_cast<std::size_t>(max_length_) + static_cast<std::size_t>(j)] =
                0.0f;
    }
    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {static_cast<int64_t>(seq_len), static_cast<int64_t>(kv_len)};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void Qwen35KvCache::write_decode_mask(TensorMap& inputs) {
    if (bound_module_ == nullptr)
        throw std::runtime_error("qwen3_5 KV cache is not bound to a decoder");
    const int32_t mask_rank = bound_module_->input_rank(names_.attention_mask);
    if (mask_rank != 2)
        throw std::runtime_error("qwen3_5 decoder has an invalid attention-mask rank");

    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t mask_width = max_length_ + 1;
    if (mask_buf_.size() != static_cast<std::size_t>(mask_width))
        mask_buf_.resize(static_cast<std::size_t>(mask_width));
    std::fill(mask_buf_.begin(), mask_buf_.end(), kMaskedScore);
    for (int32_t i = 0; i < valid; ++i)
        mask_buf_[static_cast<std::size_t>(i)] = 0.0F;
    mask_buf_.back() = 0.0F;

    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {1, static_cast<int64_t>(mask_width)};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void Qwen35KvCache::write_native_inputs(TensorMap& inputs, int32_t seq_len) {
    if (position_ + seq_len > max_length_)
        throw std::runtime_error("Qwen35KvCache: step exceeds native KV cache capacity");
    write_idx_buf_ = position_;
    kv_len_buf_ = position_ + seq_len;
    Tensor t;
    t.shape = {1};
    t.dtype = DType::kInt32;
    t.data = &write_idx_buf_;
    inputs[names_.cache_write_idx] = t;
    t.data = &kv_len_buf_;
    inputs[names_.kv_len] = t;
}

void Qwen35KvCache::prepare_step(TensorMap& inputs, int32_t seq_len) {
    if (seq_len <= 0)
        seq_len = 1;
    write_position_input(inputs, seq_len);
    if (native_) {
        write_native_inputs(inputs, seq_len);
        return;
    }
    if (seq_len > 1)
        write_batched_mask(inputs, seq_len);
    else
        write_decode_mask(inputs);
}

void Qwen35KvCache::prepare_bidirectional_step(TensorMap& inputs, int32_t seq_len) {
    if (seq_len <= 0)
        seq_len = 1;
    write_position_input(inputs, seq_len);
    write_bidirectional_mask(inputs, seq_len);
}

void Qwen35KvCache::bind_to(ITrtModule& module) {
    if (names_.cache_k.empty())
        throw std::runtime_error("qwen3_5 KV cache has no cache tensor names");
    bound_module_ = &module;
    has_position_input_ = module.has_input(names_.position_id);
    if (native_) {
        const std::vector<int64_t> expected_cache_shape{1, num_kv_heads_, max_length_, head_dim_};
        if (!module.has_input(names_.cache_write_idx) || !module.has_input(names_.kv_len)) {
            throw std::runtime_error("qwen3_5 native KV decoder is missing cache_write_idx/kv_len");
        }
        for (int32_t i = 0; i < num_layers_; ++i) {
            const auto layer = static_cast<std::size_t>(i);
            for (const auto* name : {&names_.cache_k[layer], &names_.cache_v[layer]}) {
                if (!module.has_input(*name) || module.input_rank(*name) != 4 ||
                    module.input_is_dynamic(*name) ||
                    module.tensor_shape(*name) != expected_cache_shape) {
                    throw std::runtime_error(
                        "qwen3_5 decoder does not match its native KV-cache contract");
                }
                if (module.tensor_dtype(*name) != cache_dtype_)
                    throw std::runtime_error(
                        "qwen3_5 decoder KV storage dtype disagrees with runtime.json");
            }
        }
        for (int32_t i = 0; i < num_layers_; ++i) {
            const auto layer = static_cast<std::size_t>(i);
            // Updated cache outputs alias the inputs through IKVCacheUpdateLayer.
            module.bind_external(names_.cache_k[layer], cache_k_[layer].data());
            module.bind_external(names_.cache_v[layer], cache_v_[layer].data());
        }
        return;
    }

    const std::vector<int64_t> expected_cache_shape{max_length_, kv_dim_};
    const int32_t mask_rank = module.input_rank(names_.attention_mask);
    if (mask_rank != 2)
        throw std::runtime_error("qwen3_5 decoder has an invalid attention-mask rank");

    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto layer = static_cast<std::size_t>(i);
        for (const auto* name : {&names_.cache_k[layer], &names_.cache_v[layer]}) {
            if (!module.has_input(*name) || module.input_rank(*name) != 2 ||
                module.input_is_dynamic(*name) ||
                module.tensor_shape(*name) != expected_cache_shape) {
                throw std::runtime_error(
                    "qwen3_5 decoder does not match its fixed KV-cache contract");
            }
            if (module.tensor_dtype(*name) != cache_dtype_)
                throw std::runtime_error(
                    "qwen3_5 decoder KV storage dtype disagrees with runtime.json");
        }
        for (const auto* name : {&names_.present_k[layer], &names_.present_v[layer]}) {
            if (!module.has_output(*name) || module.tensor_dtype(*name) != cache_dtype_)
                throw std::runtime_error(
                    "qwen3_5 decoder KV storage dtype disagrees with runtime.json");
        }
    }
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto layer = static_cast<std::size_t>(i);
        module.bind_external(names_.cache_k[layer], cache_k_[layer].data());
        module.bind_external(names_.cache_v[layer], cache_v_[layer].data());
        module.bind_external(names_.present_k[layer], present_k_[layer].data());
        module.bind_external(names_.present_v[layer], present_v_[layer].data());
    }
}

void Qwen35KvCache::bind_cache_inputs(ITrtModule& module) {
    // A verifier borrows cache data, not the target decoder's input schema.
    // Keep has_position_input_ from bind_to(); verification uses position_ids.
    const std::vector<int64_t> expected_cache_shape =
        native_ ? std::vector<int64_t>{1, num_kv_heads_, max_length_, head_dim_}
                : std::vector<int64_t>{max_length_, kv_dim_};
    const int32_t expected_rank = native_ ? 4 : 2;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        for (const auto* name : {&names_.cache_k[li], &names_.cache_v[li]}) {
            if (!module.has_input(*name) || module.input_rank(*name) != expected_rank ||
                module.input_is_dynamic(*name) ||
                module.tensor_shape(*name) != expected_cache_shape)
                throw std::runtime_error("qwen3_5 consumer does not match its KV-cache contract");
            if (module.tensor_dtype(*name) != cache_dtype_)
                throw std::runtime_error(
                    "qwen3_5 consumer KV storage dtype disagrees with runtime.json");
        }
    }
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        module.bind_external(names_.cache_k[li], cache_k_[li].data());
        module.bind_external(names_.cache_v[li], cache_v_[li].data());
    }
}

void Qwen35KvCache::write_prefill_kv(const std::vector<const void*>& prefill_k,
                                     const std::vector<const void*>& prefill_v, int32_t seq_len) {
    if (seq_len <= 0)
        return;
    if (seq_len > max_length_)
        throw std::runtime_error("Qwen35KvCache::write_prefill_kv: seq_len exceeds max_length");
    if (static_cast<int32_t>(prefill_k.size()) != num_layers_ ||
        static_cast<int32_t>(prefill_v.size()) != num_layers_) {
        throw std::runtime_error(
            "Qwen35KvCache::write_prefill_kv: per-layer pointer count mismatch");
    }
    const auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;
    const auto block_bytes = static_cast<std::size_t>(seq_len) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        cudaMemcpyAsync(cache_k_[li].data(), prefill_k[li], block_bytes, cudaMemcpyDeviceToDevice,
                        stream_);
        cudaMemcpyAsync(cache_v_[li].data(), prefill_v[li], block_bytes, cudaMemcpyDeviceToDevice,
                        stream_);
    }
    position_ = seq_len;
}

void Qwen35KvCache::append_prefill_kv(const std::vector<const void*>& prefill_k,
                                      const std::vector<const void*>& prefill_v, int32_t seq_len) {
    if (seq_len <= 0)
        return;
    if (position_ + seq_len > max_length_)
        throw std::runtime_error("Qwen35KvCache::append_prefill_kv: append exceeds max_length");
    if (static_cast<int32_t>(prefill_k.size()) != num_layers_ ||
        static_cast<int32_t>(prefill_v.size()) != num_layers_) {
        throw std::runtime_error(
            "Qwen35KvCache::append_prefill_kv: per-layer pointer count mismatch");
    }
    const auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;
    const auto block_bytes = static_cast<std::size_t>(seq_len) * row_bytes;
    const auto offset = static_cast<std::size_t>(position_) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        cudaMemcpyAsync(static_cast<uint8_t*>(cache_k_[li].data()) + offset, prefill_k[li],
                        block_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(static_cast<uint8_t*>(cache_v_[li].data()) + offset, prefill_v[li],
                        block_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    position_ += seq_len;
}

void Qwen35KvCache::append_prefill_from(const ITrtModule& module, int32_t seq_len) {
    std::vector<const void*> keys(static_cast<std::size_t>(num_layers_));
    std::vector<const void*> values(static_cast<std::size_t>(num_layers_));
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto layer = static_cast<std::size_t>(i);
        keys[layer] = module.device_ptr(names_.present_k[layer]);
        values[layer] = module.device_ptr(names_.present_v[layer]);
        if (keys[layer] == nullptr || values[layer] == nullptr)
            throw std::runtime_error("qwen3_5 prefill context has no present K/V output");
    }
    append_prefill_kv(keys, values, seq_len);
}

void Qwen35KvCache::set_position(int32_t position) {
    position_ = std::max(0, std::min(position, max_length_));
}

void Qwen35KvCache::advance(int32_t n_tokens) {
    if (native_) {
        if (n_tokens <= 0 || position_ + n_tokens > max_length_)
            throw std::runtime_error(
                "Qwen35KvCache::advance: native KV cache advance out of bounds");
        position_ += n_tokens;
        return;
    }

    // For now, only single-token advance is supported.
    // n_tokens > 1 reserved for future batched prefill (TASK-10).
    assert(n_tokens == 1 && "Qwen35KvCache::advance: only n_tokens==1 supported");
    (void)n_tokens;

    // Generation stops when the cache is full (the pipeline checks before each
    // step), so a row that does not fit is a caller error. Dropping the oldest
    // rows instead would silently discard the prompt.
    if (position_ >= max_length_)
        throw std::runtime_error("Qwen35KvCache::advance: the KV cache is full");

    // Copy present K/V (single row) into cache at current position.
    // present_k_[layer] is [1, kv_dim] → copy to cache_k_[layer][position_, :]
    const auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;
    const auto offset = static_cast<std::size_t>(position_) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        cudaMemcpyAsync(static_cast<uint8_t*>(cache_k_[li].data()) + offset, present_k_[li].data(),
                        row_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(static_cast<uint8_t*>(cache_v_[li].data()) + offset, present_v_[li].data(),
                        row_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    ++position_;
}

void Qwen35KvCache::reset() {
    // Reset only the logical sequence length. Attention masks hide every
    // stale cache row, and each present row is overwritten before use.
    position_ = 0;
}

std::size_t Qwen35KvCache::device_memory_bytes() const {
    std::size_t total = 0;
    for (const auto& t : cache_k_)
        total += t.nbytes();
    for (const auto& t : cache_v_)
        total += t.nbytes();
    for (const auto& t : present_k_)
        total += t.nbytes();
    for (const auto& t : present_v_)
        total += t.nbytes();
    return total;
}

bool Qwen35KvCache::ok() const {
    if (cache_k_.size() != static_cast<std::size_t>(num_layers_))
        return false;
    for (const auto& t : cache_k_) {
        if (!t.ok())
            return false;
    }
    return true;
}

} // namespace trtmc
