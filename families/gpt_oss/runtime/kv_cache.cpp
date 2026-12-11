/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gpt_oss/runtime/kv_cache.h"

#include "families/gpt_oss/runtime/tensor_names.h"
#include "trtmc/internal/config.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace trtmc {

namespace {

void require_tensor_shape(const ITrtModule& module, const std::string& name,
                          const std::vector<int64_t>& expected, bool input, DType dtype) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    if (!exists) {
        throw std::runtime_error("standard decoder contract is missing " +
                                 std::string(input ? "input '" : "output '") + name + "'");
    }
    if (module.tensor_shape(name) != expected || module.tensor_dtype(name) != dtype) {
        throw std::runtime_error("standard decoder contract shape or dtype mismatch for '" + name +
                                 "'");
    }
}

} // namespace

void GptOssKvCache::validate_plan(const ITrtModule& module, int32_t layers, int32_t capacity,
                                  int32_t kv_width, DType dtype) {
    const auto inputs = module.input_info();
    const auto cache_inputs = std::count_if(inputs.begin(), inputs.end(), [](const TensorInfo& t) {
        return t.name.compare(0, 8, "cache_k_") == 0 || t.name.compare(0, 8, "cache_v_") == 0;
    });
    if (cache_inputs != static_cast<int64_t>(layers) * 2)
        throw std::runtime_error("gpt_oss layer count differs from the plan's cache inputs");
    const std::vector<int64_t> shape{capacity, kv_width};
    for (int32_t layer = 0; layer < layers; ++layer)
        for (const auto* stem : {"cache_k", "cache_v"})
            require_tensor_shape(module, gpt_oss_layer_tensor_name(stem, layer), shape, true,
                                 dtype);
}

GptOssKvCache::GptOssKvCache(int32_t num_layers, int32_t max_length, int32_t kv_dim,
                             cudaStream_t stream, DType cache_dtype, GptOssKvCacheNames names)
    : num_layers_(num_layers), max_length_(max_length), kv_dim_(kv_dim), stream_(stream),
      cache_dtype_(cache_dtype), cache_element_size_(dtype_size(cache_dtype)),
      names_(std::move(names)) {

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
            names_.present_k.push_back("present_k" + suffix);
            names_.present_v.push_back("present_v" + suffix);
        }
    }

    cache_k_.reserve(static_cast<std::size_t>(num_layers));
    cache_v_.reserve(static_cast<std::size_t>(num_layers));
    present_k_.reserve(static_cast<std::size_t>(num_layers));
    present_v_.reserve(static_cast<std::size_t>(num_layers));

    for (int32_t i = 0; i < num_layers; ++i) {
        cache_k_.emplace_back(std::vector<int64_t>{max_length, kv_dim}, cache_dtype_, stream);
        cache_v_.emplace_back(std::vector<int64_t>{max_length, kv_dim}, cache_dtype_, stream);
        present_k_.emplace_back(std::vector<int64_t>{1, kv_dim}, cache_dtype_, stream);
        present_v_.emplace_back(std::vector<int64_t>{1, kv_dim}, cache_dtype_, stream);
    }

    // Pre-allocate mask buffer: [max_length + 1] for dense causal mask.
    mask_buf_.resize(static_cast<std::size_t>(max_length) + 1);

    reset();
}

// Masked score constant is model-local.
static constexpr float kMaskedScore = -1.0e4F;

void GptOssKvCache::write_position_input(TensorMap& inputs, int32_t seq_len) {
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

void GptOssKvCache::write_batched_mask(TensorMap& inputs, int32_t seq_len) {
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

void GptOssKvCache::write_bidirectional_mask(TensorMap& inputs, int32_t seq_len) {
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

void GptOssKvCache::write_decode_mask(TensorMap& inputs) {
    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t mask_width = max_length_ + 1;

    if (mask_buf_.size() < static_cast<std::size_t>(mask_width))
        mask_buf_.assign(static_cast<std::size_t>(mask_width), kMaskedScore);
    std::fill(mask_buf_.begin(), mask_buf_.begin() + mask_width, kMaskedScore);
    for (int32_t i = 0; i < valid; ++i)
        mask_buf_[static_cast<std::size_t>(i)] = 0.0f;
    mask_buf_[static_cast<std::size_t>(mask_width - 1)] = 0.0f;

    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {1, mask_width};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void GptOssKvCache::prepare_step(TensorMap& inputs, int32_t seq_len) {
    if (seq_len <= 0)
        seq_len = 1;
    write_position_input(inputs, seq_len);
    if (seq_len > 1)
        write_batched_mask(inputs, seq_len);
    else
        write_decode_mask(inputs);
}

void GptOssKvCache::prepare_bidirectional_step(TensorMap& inputs, int32_t seq_len) {
    if (seq_len <= 0)
        seq_len = 1;
    write_position_input(inputs, seq_len);
    write_bidirectional_mask(inputs, seq_len);
}

void GptOssKvCache::bind_to(ITrtModule& module) {
    has_position_input_ = module.has_input(names_.position_id);
    require_tensor_shape(module, names_.attention_mask, {1, max_length_ + 1}, true,
                         DType::kFloat32);
    if (has_position_input_)
        require_tensor_shape(module, names_.position_id, {1}, true, DType::kInt32);
    const std::vector<int64_t> cache_shape{max_length_, kv_dim_};
    const std::vector<int64_t> present_shape{1, kv_dim_};

    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        require_tensor_shape(module, names_.cache_k[li], cache_shape, true, cache_dtype_);
        require_tensor_shape(module, names_.cache_v[li], cache_shape, true, cache_dtype_);
        require_tensor_shape(module, names_.present_k[li], present_shape, false, cache_dtype_);
        require_tensor_shape(module, names_.present_v[li], present_shape, false, cache_dtype_);
        module.bind_external(names_.cache_k[li], cache_k_[li].data());
        module.bind_external(names_.cache_v[li], cache_v_[li].data());
        module.bind_external(names_.present_k[li], present_k_[li].data());
        module.bind_external(names_.present_v[li], present_v_[li].data());
    }
}

void GptOssKvCache::bind_cache_inputs(ITrtModule& module) {
    has_position_input_ = module.has_input(names_.position_id);
    const std::vector<int64_t> cache_shape{max_length_, kv_dim_};
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        require_tensor_shape(module, names_.cache_k[li], cache_shape, true, cache_dtype_);
        require_tensor_shape(module, names_.cache_v[li], cache_shape, true, cache_dtype_);
        module.bind_external(names_.cache_k[li], cache_k_[li].data());
        module.bind_external(names_.cache_v[li], cache_v_[li].data());
    }
}

void GptOssKvCache::check_prefill_outputs(const ITrtModule& module, int32_t sequence_length) const {
    for (std::size_t layer = 0; layer < names_.present_k.size(); ++layer) {
        for (const auto& name : {names_.present_k[layer], names_.present_v[layer]}) {
            const auto shape = module.tensor_shape(name);
            if (!module.has_output(name) || module.tensor_dtype(name) != cache_dtype_ ||
                shape.size() != 2 || shape[0] < sequence_length || shape[1] != kv_dim_)
                throw std::runtime_error("gpt_oss incompatible prefill KV output: " + name);
        }
    }
}

void GptOssKvCache::write_prefill_kv(const std::vector<const void*>& prefill_k,
                                     const std::vector<const void*>& prefill_v, int32_t seq_len) {
    if (seq_len <= 0)
        return;
    if (seq_len > max_length_)
        throw std::runtime_error("GptOssKvCache::write_prefill_kv: seq_len exceeds max_length");
    if (static_cast<int32_t>(prefill_k.size()) != num_layers_ ||
        static_cast<int32_t>(prefill_v.size()) != num_layers_) {
        throw std::runtime_error(
            "GptOssKvCache::write_prefill_kv: per-layer pointer count mismatch");
    }
    const auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;
    const auto block_bytes = static_cast<std::size_t>(seq_len) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        if (cudaMemcpyAsync(cache_k_[li].data(), prefill_k[li], block_bytes,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            throw std::runtime_error("gpt_oss KV cache copy failed");
        if (cudaMemcpyAsync(cache_v_[li].data(), prefill_v[li], block_bytes,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            throw std::runtime_error("gpt_oss KV cache copy failed");
    }
    position_ = seq_len;
}

void GptOssKvCache::append_prefill_kv(const std::vector<const void*>& prefill_k,
                                      const std::vector<const void*>& prefill_v, int32_t seq_len) {
    if (seq_len <= 0)
        return;
    if (position_ + seq_len > max_length_)
        throw std::runtime_error("GptOssKvCache::append_prefill_kv: append exceeds max_length");
    if (static_cast<int32_t>(prefill_k.size()) != num_layers_ ||
        static_cast<int32_t>(prefill_v.size()) != num_layers_) {
        throw std::runtime_error(
            "GptOssKvCache::append_prefill_kv: per-layer pointer count mismatch");
    }
    const auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;
    const auto block_bytes = static_cast<std::size_t>(seq_len) * row_bytes;
    const auto offset = static_cast<std::size_t>(position_) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(cache_k_[li].data()) + offset, prefill_k[li],
                            block_bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            throw std::runtime_error("gpt_oss KV cache copy failed");
        if (cudaMemcpyAsync(static_cast<uint8_t*>(cache_v_[li].data()) + offset, prefill_v[li],
                            block_bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            throw std::runtime_error("gpt_oss KV cache copy failed");
    }
    position_ += seq_len;
}

void GptOssKvCache::set_position(int32_t position) {
    position_ = std::max(0, std::min(position, max_length_));
}

void GptOssKvCache::advance(int32_t n_tokens) {
    // For now, only single-token advance is supported.
    // n_tokens > 1 reserved for future batched prefill (TASK-10).
    assert(n_tokens == 1 && "GptOssKvCache::advance: only n_tokens==1 supported");
    (void)n_tokens;

    // Generation stops when the cache is full (the pipeline checks before each
    // step), so a row that does not fit is a caller error. Dropping the oldest
    // rows instead would silently discard the prompt.
    if (position_ >= max_length_)
        throw std::runtime_error("GptOssKvCache::advance: the KV cache is full");

    // Copy present K/V (single row) into cache at current position.
    // present_k_[layer] is [1, kv_dim] → copy to cache_k_[layer][position_, :]
    const auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;
    const auto offset = static_cast<std::size_t>(position_) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(cache_k_[li].data()) + offset,
                            present_k_[li].data(), row_bytes, cudaMemcpyDeviceToDevice,
                            stream_) != cudaSuccess)
            throw std::runtime_error("gpt_oss KV cache copy failed");
        if (cudaMemcpyAsync(static_cast<uint8_t*>(cache_v_[li].data()) + offset,
                            present_v_[li].data(), row_bytes, cudaMemcpyDeviceToDevice,
                            stream_) != cudaSuccess)
            throw std::runtime_error("gpt_oss KV cache copy failed");
    }
    ++position_;
}

void GptOssKvCache::set_prompt_length(int32_t prompt_length) {
    if (prompt_length > max_length_) {
        throw internal::ConfigError("gpt_oss prompt has " + std::to_string(prompt_length) +
                                    " tokens but the KV cache holds " +
                                    std::to_string(max_length_) +
                                    "; rebuild the bundle with a larger --max-sequence-length or "
                                    "shorten the prompt");
    }
}

void GptOssKvCache::reset() {
    // Reset only the logical sequence length. Attention masks hide every
    // stale cache row, and each present row is overwritten before use.
    position_ = 0;
}

std::size_t GptOssKvCache::device_memory_bytes() const {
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

bool GptOssKvCache::ok() const {
    if (cache_k_.size() != static_cast<std::size_t>(num_layers_))
        return false;
    for (const auto& t : cache_k_) {
        if (!t.ok())
            return false;
    }
    return true;
}

} // namespace trtmc
