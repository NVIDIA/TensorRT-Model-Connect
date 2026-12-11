/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llama/runtime/kv_cache.h"

#include "trtmc/internal/config.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace trtmc {

// Native engines with `key_positions` attend over the valid context rounded up
// to this many rows, so the input shape changes once every 32 tokens.
constexpr int32_t kNativeKeyRowBucket = 32;

namespace {

void validate_native_scalar_input(ITrtModule& module, const std::string& name) {
    if (module.tensor_dtype(name) != DType::kInt32 ||
        module.tensor_shape(name) != std::vector<int64_t>{1}) {
        throw std::runtime_error("Llama native KV input '" + name + "' must be int32 [1]");
    }
}

bool valid_native_cache_shape(const std::vector<int64_t>& shape, int32_t max_length,
                              int32_t kv_dim) {
    if (shape.size() != 4)
        return false;
    if (shape[0] != 1 || shape[2] != static_cast<int64_t>(max_length))
        return false;
    if (shape[1] <= 0 || shape[3] <= 0)
        return false;
    return shape[1] <= kv_dim && shape[3] <= kv_dim && shape[1] * shape[3] == kv_dim;
}

void validate_native_cache_pair(ITrtModule& module, const std::string& cache_name,
                                const std::string& present_name, int32_t max_length, int32_t kv_dim,
                                DType cache_dtype) {
    if (!module.has_input(cache_name) || !module.has_output(present_name)) {
        throw std::runtime_error("Llama native KV engine is missing cache/present pair '" +
                                 cache_name + "'/'" + present_name + "'");
    }
    const auto cache_shape = module.tensor_shape(cache_name);
    const auto present_shape = module.tensor_shape(present_name);
    if (!valid_native_cache_shape(cache_shape, max_length, kv_dim) ||
        present_shape != cache_shape) {
        throw std::runtime_error("Llama native KV cache/present tensors must share static "
                                 "[1,Hkv,max_length,D] shape");
    }
    if (module.tensor_dtype(cache_name) != cache_dtype ||
        module.tensor_dtype(present_name) != cache_dtype) {
        throw std::runtime_error("Llama native KV cache dtype does not match model precision");
    }
}

// Runtime-sized engines accept any cache row count from one row through the
// allocation. Binding the valid prefix rounded up to this bucket keeps the cost
// of each step proportional to the context while changing the bound shape (and
// recapturing a decoder CUDA graph) only once per bucket.
constexpr int32_t kRuntimeCacheRowBucket = 32;

bool all_tensors_ok(const std::vector<DeviceTensor>& tensors) {
    for (const auto& tensor : tensors) {
        if (!tensor.ok())
            return false;
    }
    return true;
}

} // namespace

void validate_llama_kv_plan(const ITrtModule& module, const LlamaKvPlanLayout& layout,
                            int32_t query_rows) {
    if (layout.layers <= 0 || layout.capacity <= 0 || layout.capacity > INT32_MAX / 2 ||
        layout.heads <= 0 || layout.head_dim <= 0 || query_rows <= 0 ||
        query_rows > layout.capacity || int64_t{layout.heads} * layout.head_dim > INT32_MAX)
        throw std::runtime_error("invalid Llama plan or KV dimensions");

    auto cache_tensor_count = [](const std::vector<TensorInfo>& info, const char* key,
                                 const char* value) {
        return std::count_if(info.begin(), info.end(), [&](const TensorInfo& tensor) {
            return tensor.name.rfind(key, 0) == 0 || tensor.name.rfind(value, 0) == 0;
        });
    };
    const auto expected = int64_t{layout.layers} * 2;
    if (cache_tensor_count(module.input_info(), "cache_k_", "cache_v_") != expected ||
        cache_tensor_count(module.output_info(), "present_k_", "present_v_") != expected)
        throw std::runtime_error("Llama cache layer count disagrees with the plan");
    if (module.has_input("cache_write_indices") != layout.native ||
        module.has_input("key_value_lengths") != layout.native || (layout.native && layout.dynamic))
        throw std::runtime_error("Llama cache update mode disagrees with the plan");
    if (layout.native) {
        for (const char* name : {"cache_write_indices", "key_value_lengths"})
            if (module.tensor_dtype(name) != DType::kInt32 ||
                module.tensor_shape(name) != std::vector<int64_t>{1})
                throw std::runtime_error("invalid Llama native cache scalar");
    }
    const int64_t width = int64_t{layout.heads} * layout.head_dim;
    const std::vector<int64_t> largest =
        layout.native ? std::vector<int64_t>{1, layout.heads, layout.capacity, layout.head_dim}
                      : std::vector<int64_t>{layout.capacity, width};
    const std::vector<int64_t> present =
        layout.native ? largest : std::vector<int64_t>{query_rows, width};
    const std::vector<int64_t> minimum{1, width};
    for (int32_t i = 0; i < layout.layers; ++i) {
        for (const char* kind : {"k", "v"}) {
            const auto suffix = std::string(kind) + "_" + std::to_string(i);
            const auto input = "cache_" + suffix, output = "present_" + suffix;
            if (!module.has_input(input) || !module.has_output(output) ||
                module.tensor_dtype(input) != layout.dtype ||
                module.tensor_dtype(output) != layout.dtype ||
                module.input_is_dynamic(input) != layout.dynamic ||
                module.tensor_shape(output) != present)
                throw std::runtime_error("Llama decoder cache tensor disagrees with bundle: " +
                                         suffix);
            if (layout.dynamic) {
                const auto profile = module.profile_idx();
                const auto current = module.tensor_shape(input);
                if (current.size() != 2 || current[0] < 1 || current[0] > layout.capacity ||
                    current[1] != width ||
                    module.input_profile_shape(input, profile, ProfileShapeSelector::kMin) !=
                        minimum ||
                    module.input_profile_shape(input, profile, ProfileShapeSelector::kMax) !=
                        largest)
                    throw std::runtime_error("Llama dynamic cache profile mismatch: " + input);
            } else if (module.tensor_shape(input) != largest)
                throw std::runtime_error("Llama fixed cache input mismatch: " + input);
        }
    }
}

LlamaKvCache::LlamaKvCache(int32_t num_layers, int32_t max_length, int32_t kv_dim,
                           cudaStream_t stream, DType cache_dtype, LlamaKvCacheNames names)
    : num_layers_(num_layers), max_length_(max_length), kv_dim_(kv_dim), stream_(stream),
      cache_dtype_(cache_dtype), cache_element_size_(dtype_size(cache_dtype)),
      names_(std::move(names)) {

    if (num_layers <= 0 || max_length <= 0 || max_length > INT32_MAX / 2 || kv_dim <= 0)
        throw std::invalid_argument("Llama KV cache dimensions are not representable");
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
    const auto expected_names = static_cast<std::size_t>(num_layers);
    if (names_.cache_k.size() != expected_names || names_.cache_v.size() != expected_names ||
        names_.present_k.size() != expected_names || names_.present_v.size() != expected_names) {
        throw std::invalid_argument("LlamaKvCache: per-layer tensor name count mismatch");
    }

    cache_k_.reserve(static_cast<std::size_t>(num_layers));
    cache_v_.reserve(static_cast<std::size_t>(num_layers));
    present_k_.reserve(static_cast<std::size_t>(num_layers));
    present_v_.reserve(static_cast<std::size_t>(num_layers));

    for (int32_t i = 0; i < num_layers; ++i) {
        cache_k_.emplace_back(std::vector<int64_t>{max_length, kv_dim}, cache_dtype_, stream);
        if (!cache_k_.back().ok())
            return;
        cache_v_.emplace_back(std::vector<int64_t>{max_length, kv_dim}, cache_dtype_, stream);
        if (!cache_v_.back().ok())
            return;
    }

    if (cache_dtype_ == DType::kFloat8E4M3) {
        // Packed prefill dequantizes unwritten rows before applying the mask.
        // Seed them with finite zero once, rather than clearing on each request.
        for (int32_t i = 0; i < num_layers; ++i) {
            for (auto* tensor : {&cache_k_[i], &cache_v_[i]}) {
                const auto status = cudaMemsetAsync(tensor->data(), 0, tensor->nbytes(), stream_);
                if (status != cudaSuccess)
                    throw std::runtime_error(
                        std::string("Cannot initialize packed Llama KV cache: ") +
                        cudaGetErrorString(status));
            }
        }
        // The prefill module may consume these buffers on a different stream.
        const auto status = cudaStreamSynchronize(stream_);
        if (status != cudaSuccess)
            throw std::runtime_error(
                std::string("Cannot complete packed Llama KV initialization: ") +
                cudaGetErrorString(status));
    }

    // Pre-allocate mask buffer: [max_length + 1] for dense causal mask.
    mask_buf_.resize(static_cast<std::size_t>(max_length) + 1);
    key_positions_.resize(static_cast<std::size_t>(max_length));
    std::iota(key_positions_.begin(), key_positions_.end(), 0);

    reset();
}

// The optional active-row `key_positions` input must be a rank-1 int32 tensor.
static bool has_key_positions_input(ITrtModule& module, const std::string& name) {
    if (!module.has_input(name))
        return false;
    if (module.tensor_dtype(name) != DType::kInt32 || module.tensor_shape(name).size() != 1)
        throw std::runtime_error("native KV input '" + name + "' must be int32 [R]");
    return true;
}

bool LlamaKvCache::configure_binding_mode(ITrtModule& module) {
    const bool has_write_indices = module.has_input(names_.cache_write_indices);
    const bool has_kv_lengths = module.has_input(names_.key_value_lengths);
    if (has_write_indices != has_kv_lengths) {
        throw std::runtime_error("Llama native KV engine must expose both cache_write_indices and "
                                 "key_value_lengths");
    }

    const bool native_mode = has_write_indices && has_kv_lengths;
    if (binding_mode_initialized_ && native_mode != native_kv_update_enabled_) {
        throw std::runtime_error(
            "Llama prefill and decode engines use incompatible KV cache contracts");
    }
    binding_mode_initialized_ = true;
    native_kv_update_enabled_ = native_mode;
    slices_active_rows_ = native_mode && has_key_positions_input(module, names_.key_positions);
    if (native_mode)
        validate_native_kv_contract(module);
    return native_mode;
}

void LlamaKvCache::validate_native_kv_contract(ITrtModule& module) const {
    validate_native_scalar_input(module, names_.cache_write_indices);
    validate_native_scalar_input(module, names_.key_value_lengths);

    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto li = static_cast<std::size_t>(i);
        validate_native_cache_pair(module, names_.cache_k[li], names_.present_k[li], max_length_,
                                   kv_dim_, cache_dtype_);
        validate_native_cache_pair(module, names_.cache_v[li], names_.present_v[li], max_length_,
                                   kv_dim_, cache_dtype_);
    }
}

void LlamaKvCache::ensure_standard_present_buffers() {
    if (!present_k_.empty())
        return;
    for (int32_t i = 0; i < num_layers_; ++i) {
        present_k_.emplace_back(std::vector<int64_t>{1, kv_dim_}, cache_dtype_, stream_);
        present_v_.emplace_back(std::vector<int64_t>{1, kv_dim_}, cache_dtype_, stream_);
        if (!present_k_.back().ok() || !present_v_.back().ok()) {
            throw std::runtime_error("Llama standard KV present-buffer allocation failed");
        }
    }
}

void LlamaKvCache::bind_native_cache(ITrtModule& module) {
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto li = static_cast<std::size_t>(i);
        module.bind_external(names_.cache_k[li], cache_k_[li].data());
        module.bind_external(names_.cache_v[li], cache_v_[li].data());
        if (module.device_ptr(names_.cache_k[li]) != cache_k_[li].data() ||
            module.device_ptr(names_.present_k[li]) != cache_k_[li].data() ||
            module.device_ptr(names_.cache_v[li]) != cache_v_[li].data() ||
            module.device_ptr(names_.present_v[li]) != cache_v_[li].data()) {
            throw std::runtime_error(
                "Llama native KV engine did not preserve cache/present aliasing");
        }
    }
}

void LlamaKvCache::validate_native_aliases(const std::vector<const void*>& present_k,
                                           const std::vector<const void*>& present_v) const {
    if (static_cast<int32_t>(present_k.size()) != num_layers_ ||
        static_cast<int32_t>(present_v.size()) != num_layers_) {
        throw std::runtime_error("Llama native KV per-layer pointer count mismatch");
    }
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto li = static_cast<std::size_t>(i);
        if (present_k[li] != cache_k_[li].data() || present_v[li] != cache_v_[li].data()) {
            throw std::runtime_error(
                "Llama native prefill present tensors must alias the KV cache");
        }
    }
}

void LlamaKvCache::write_native_kv_inputs(TensorMap& inputs, int32_t seq_len) {
    if (seq_len > max_length_ - position_) {
        throw std::runtime_error("Llama sequence exceeds the model's fixed KV cache capacity");
    }
    cache_write_index_ = position_;
    key_value_length_ = position_ + seq_len;
    inputs[names_.cache_write_indices] = Tensor{&cache_write_index_, {1}, DType::kInt32};
    inputs[names_.key_value_lengths] = Tensor{&key_value_length_, {1}, DType::kInt32};
    if (slices_active_rows_) {
        inputs[names_.key_positions] =
            Tensor{key_positions_.data(), {active_key_rows(key_value_length_)}, DType::kInt32};
    }
}

int32_t LlamaKvCache::active_key_rows(int32_t valid_rows) const {
    if (valid_rows <= 0 || valid_rows > max_length_)
        throw std::invalid_argument("native KV active key rows must be within the cache capacity");
    const auto bucket = static_cast<int64_t>(kNativeKeyRowBucket);
    const auto rounded = (static_cast<int64_t>(valid_rows) + bucket - 1) / bucket * bucket;
    return static_cast<int32_t>(std::min<int64_t>(rounded, max_length_));
}

// Masked score constant is model-local.
static constexpr float kMaskedScore = -1.0e4F;

int32_t LlamaKvCache::step_cache_rows() const {
    if (!dynamic_binding_enabled_)
        return max_length_;
    const int32_t valid = std::max(1, std::min(position_, max_length_));
    const auto buckets = (int64_t{valid} + kRuntimeCacheRowBucket - 1) / kRuntimeCacheRowBucket;
    return static_cast<int32_t>(std::min<int64_t>(buckets * kRuntimeCacheRowBucket, max_length_));
}

void LlamaKvCache::bind_dynamic_cache_rows(ITrtModule& module, int32_t cache_rows) {
    const std::vector<int64_t> cache_shape{cache_rows, kv_dim_};
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto layer = static_cast<std::size_t>(i);
        module.bind_external(names_.cache_k[layer], cache_k_[layer].data(), cache_shape);
        module.bind_external(names_.cache_v[layer], cache_v_[layer].data(), cache_shape);
    }
    bound_cache_rows_ = cache_rows;
}

void LlamaKvCache::rebind_cache_rows(int32_t cache_rows) {
    if (!dynamic_binding_enabled_ || bound_module_ == nullptr || cache_rows == bound_cache_rows_)
        return;
    bind_dynamic_cache_rows(*bound_module_, cache_rows);
}

void LlamaKvCache::write_position_input(TensorMap& inputs, int32_t seq_len) {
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

void LlamaKvCache::write_batched_mask(TensorMap& inputs, int32_t seq_len) {
    // Batched prefill mask: (seq_len, rows + seq_len), rows = bound cache rows.
    // Columns [0, valid) are visible cache, [valid, rows) are stale slots,
    // [rows, rows+seq_len) are the new tokens — causal so token i sees
    // tokens 0..i.
    const int32_t rows = step_cache_rows();
    rebind_cache_rows(rows);
    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t kv_len = rows + seq_len;
    const std::size_t total = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_len);
    mask_buf_.assign(total, kMaskedScore);
    for (int32_t i = 0; i < seq_len; ++i) {
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(kv_len);
        for (int32_t j = 0; j < valid; ++j)
            mask_buf_[row + static_cast<std::size_t>(j)] = 0.0f;
        for (int32_t j = 0; j <= i; ++j)
            mask_buf_[row + static_cast<std::size_t>(rows) + static_cast<std::size_t>(j)] = 0.0f;
    }
    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {static_cast<int64_t>(seq_len), static_cast<int64_t>(kv_len)};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void LlamaKvCache::write_bidirectional_mask(TensorMap& inputs, int32_t seq_len) {
    // Diffusion block mask: all valid prefix cache rows are visible, stale cache
    // rows are hidden, and every token in the current block can see every other
    // token in the current block.
    const int32_t rows = step_cache_rows();
    rebind_cache_rows(rows);
    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t kv_len = rows + seq_len;
    const std::size_t total = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_len);
    mask_buf_.assign(total, kMaskedScore);
    for (int32_t i = 0; i < seq_len; ++i) {
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(kv_len);
        for (int32_t j = 0; j < valid; ++j)
            mask_buf_[row + static_cast<std::size_t>(j)] = 0.0f;
        for (int32_t j = 0; j < seq_len; ++j)
            mask_buf_[row + static_cast<std::size_t>(rows) + static_cast<std::size_t>(j)] = 0.0f;
    }
    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {static_cast<int64_t>(seq_len), static_cast<int64_t>(kv_len)};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void LlamaKvCache::write_decode_mask(TensorMap& inputs) {
    // Note (Jiaxin Deng): Prefill buffers start at profile OPT, so validate a one-row mask
    // against the profile minimum instead of the current buffer shape.
    if (bound_module_ == nullptr ||
        (!dynamic_binding_enabled_ &&
         bound_module_->tensor_shape(names_.attention_mask) !=
             std::vector<int64_t>{1, max_length_ + 1} &&
         (!bound_module_->input_is_dynamic(names_.attention_mask) ||
          bound_module_->input_profile_shape(names_.attention_mask, bound_module_->profile_idx(),
                                             ProfileShapeSelector::kMin) !=
              std::vector<int64_t>{1, max_length_ + 1}))) {
        throw std::runtime_error("Llama standard decoder has an invalid attention-mask contract");
    }

    const int32_t rows = step_cache_rows();
    rebind_cache_rows(rows);
    const int32_t valid = std::max(0, std::min(position_, max_length_));
    const int32_t mask_width = rows + 1;
    if (mask_buf_.size() != static_cast<std::size_t>(mask_width))
        mask_buf_.resize(static_cast<std::size_t>(mask_width));
    std::fill(mask_buf_.begin(), mask_buf_.end(), kMaskedScore);
    for (int32_t i = 0; i < valid; ++i)
        mask_buf_[static_cast<std::size_t>(i)] = 0.0F;
    mask_buf_.back() = 0.0F;

    Tensor mask_t;
    mask_t.data = mask_buf_.data();
    mask_t.shape = {1, mask_width};
    mask_t.dtype = DType::kFloat32;
    inputs[names_.attention_mask] = mask_t;
}

void LlamaKvCache::prepare_step(TensorMap& inputs, int32_t seq_len) {
    if (seq_len <= 0)
        seq_len = 1;
    write_position_input(inputs, seq_len);
    if (native_kv_update_enabled_) {
        write_native_kv_inputs(inputs, seq_len);
        return;
    }
    if (seq_len > 1)
        write_batched_mask(inputs, seq_len);
    else
        write_decode_mask(inputs);
}

void LlamaKvCache::prepare_bidirectional_step(TensorMap& inputs, int32_t seq_len) {
    if (seq_len <= 0)
        seq_len = 1;
    if (native_kv_update_enabled_) {
        throw std::runtime_error("Llama native TensorRT KV cache supports causal attention only; "
                                 "bidirectional block decoding is unsupported");
    }
    write_position_input(inputs, seq_len);
    write_bidirectional_mask(inputs, seq_len);
}

void LlamaKvCache::bind_to(ITrtModule& module) {
    bound_module_ = &module;
    has_position_input_ = module.has_input(names_.position_id);
    if (configure_binding_mode(module)) {
        dynamic_binding_enabled_ = false;
        bind_native_cache(module);
        return;
    }

    ensure_standard_present_buffers();
    dynamic_binding_enabled_ = module.input_is_dynamic(names_.cache_k.front());
    if (dynamic_binding_enabled_ && !module.input_is_dynamic(names_.attention_mask)) {
        throw std::runtime_error(
            "Llama runtime-sized KV engine must make cache and attention mask dynamic");
    }
    if (!dynamic_binding_enabled_ &&
        module.tensor_shape(names_.attention_mask) != std::vector<int64_t>{1, max_length_ + 1}) {
        throw std::runtime_error("Llama standard decoder has an invalid attention-mask contract");
    }
    const std::vector<int64_t> cache_shape{max_length_, kv_dim_};
    const std::vector<int64_t> present_shape{1, kv_dim_};
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto layer = static_cast<std::size_t>(i);
        if (!module.has_input(names_.cache_k[layer]) || !module.has_input(names_.cache_v[layer]) ||
            !module.has_output(names_.present_k[layer]) ||
            !module.has_output(names_.present_v[layer]) ||
            (!dynamic_binding_enabled_ &&
             (module.tensor_shape(names_.cache_k[layer]) != cache_shape ||
              module.tensor_shape(names_.cache_v[layer]) != cache_shape)) ||
            module.tensor_dtype(names_.cache_k[layer]) != cache_dtype_ ||
            module.tensor_dtype(names_.cache_v[layer]) != cache_dtype_ ||
            module.tensor_dtype(names_.present_k[layer]) != cache_dtype_ ||
            module.tensor_dtype(names_.present_v[layer]) != cache_dtype_ ||
            module.tensor_shape(names_.present_k[layer]) != present_shape ||
            module.tensor_shape(names_.present_v[layer]) != present_shape) {
            throw std::runtime_error("Llama standard decoder has an invalid KV contract");
        }
        if (!dynamic_binding_enabled_) {
            module.bind_external(names_.cache_k[layer], cache_k_[layer].data());
            module.bind_external(names_.cache_v[layer], cache_v_[layer].data());
        }
        module.bind_external(names_.present_k[layer], present_k_[layer].data());
        module.bind_external(names_.present_v[layer], present_v_[layer].data());
    }
    if (dynamic_binding_enabled_)
        bind_dynamic_cache_rows(module, step_cache_rows());
}

void LlamaKvCache::bind_cache_inputs(ITrtModule& module) {
    bound_module_ = &module;
    has_position_input_ = module.has_input(names_.position_id);
    if (configure_binding_mode(module)) {
        dynamic_binding_enabled_ = false;
        bind_native_cache(module);
        return;
    }

    dynamic_binding_enabled_ = module.input_is_dynamic(names_.cache_k.front());
    if (dynamic_binding_enabled_ && !module.input_is_dynamic(names_.attention_mask)) {
        throw std::runtime_error(
            "Llama runtime-sized KV engine must make cache and attention mask dynamic");
    }
    const std::vector<int64_t> cache_shape{max_length_, kv_dim_};
    for (int32_t i = 0; i < num_layers_; ++i) {
        const auto layer = static_cast<std::size_t>(i);
        if (!module.has_input(names_.cache_k[layer]) || !module.has_input(names_.cache_v[layer]) ||
            (!dynamic_binding_enabled_ &&
             (module.tensor_shape(names_.cache_k[layer]) != cache_shape ||
              module.tensor_shape(names_.cache_v[layer]) != cache_shape))) {
            throw std::runtime_error("Llama standard prefill has an invalid KV contract");
        }
        if (!dynamic_binding_enabled_) {
            module.bind_external(names_.cache_k[layer], cache_k_[layer].data());
            module.bind_external(names_.cache_v[layer], cache_v_[layer].data());
        }
    }
    if (dynamic_binding_enabled_)
        bind_dynamic_cache_rows(module, step_cache_rows());
}

void LlamaKvCache::write_prefill_kv(const std::vector<const void*>& prefill_k,
                                    const std::vector<const void*>& prefill_v, int32_t seq_len) {
    if (seq_len <= 0)
        return;
    if (seq_len > max_length_)
        throw std::runtime_error("LlamaKvCache::write_prefill_kv: seq_len exceeds max_length");
    if (static_cast<int32_t>(prefill_k.size()) != num_layers_ ||
        static_cast<int32_t>(prefill_v.size()) != num_layers_) {
        throw std::runtime_error(
            "LlamaKvCache::write_prefill_kv: per-layer pointer count mismatch");
    }
    if (native_kv_update_enabled_) {
        validate_native_aliases(prefill_k, prefill_v);
        position_ = seq_len;
        return;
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

void LlamaKvCache::append_prefill_kv(const std::vector<const void*>& prefill_k,
                                     const std::vector<const void*>& prefill_v, int32_t seq_len) {
    if (seq_len <= 0)
        return;
    if (position_ + seq_len > max_length_)
        throw std::runtime_error("LlamaKvCache::append_prefill_kv: append exceeds max_length");
    if (static_cast<int32_t>(prefill_k.size()) != num_layers_ ||
        static_cast<int32_t>(prefill_v.size()) != num_layers_) {
        throw std::runtime_error(
            "LlamaKvCache::append_prefill_kv: per-layer pointer count mismatch");
    }
    if (native_kv_update_enabled_) {
        validate_native_aliases(prefill_k, prefill_v);
        position_ += seq_len;
        return;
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

void LlamaKvCache::set_position(int32_t position) {
    position_ = std::max(0, std::min(position, max_length_));
}

void LlamaKvCache::advance(int32_t n_tokens) {
    // For now, only single-token advance is supported.
    // n_tokens > 1 reserved for future batched prefill (TASK-10).
    assert(n_tokens == 1 && "LlamaKvCache::advance: only n_tokens==1 supported");
    (void)n_tokens;

    if (native_kv_update_enabled_) {
        if (position_ >= max_length_) {
            throw std::runtime_error("Llama sequence exceeds the model's fixed KV cache capacity");
        }
        ++position_;
        return;
    }

    // Generation stops when the cache is full (the pipeline checks before each
    // step), so a row that does not fit is a caller error. Dropping the oldest
    // rows instead would silently discard the prompt.
    if (position_ >= max_length_)
        throw std::runtime_error("LlamaKvCache::advance: the KV cache is full");

    // Copy present K/V (single row) into cache at current position.
    // present_k_[layer] is [1, kv_dim] → copy to cache_k_[layer][position_, :]
    auto row_bytes = static_cast<std::size_t>(kv_dim_) * cache_element_size_;

    auto offset = static_cast<std::size_t>(position_) * row_bytes;
    for (int32_t i = 0; i < num_layers_; ++i) {
        auto li = static_cast<std::size_t>(i);
        cudaMemcpyAsync(static_cast<uint8_t*>(cache_k_[li].data()) + offset, present_k_[li].data(),
                        row_bytes, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(static_cast<uint8_t*>(cache_v_[li].data()) + offset, present_v_[li].data(),
                        row_bytes, cudaMemcpyDeviceToDevice, stream_);
    }
    ++position_;
}

void LlamaKvCache::set_prompt_length(int32_t prompt_length) {
    if (prompt_length > max_length_) {
        throw internal::ConfigError("llama prompt has " + std::to_string(prompt_length) +
                                    " tokens but the KV cache holds " +
                                    std::to_string(max_length_) +
                                    "; rebuild the bundle with a larger --max-sequence-length or "
                                    "shorten the prompt");
    }
}

void LlamaKvCache::reset() {
    // Reset only the logical sequence length. Attention masks hide every
    // stale cache row, and each present row is overwritten before use.
    position_ = 0;
    cache_write_index_ = 0;
    key_value_length_ = 0;
}

std::size_t LlamaKvCache::device_memory_bytes() const {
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

bool LlamaKvCache::ok() const {
    const auto expected_layers = static_cast<std::size_t>(num_layers_);
    if (cache_k_.size() != expected_layers)
        return false;
    if (cache_v_.size() != expected_layers)
        return false;
    return all_tensors_ok(cache_k_) && all_tensors_ok(cache_v_) && all_tensors_ok(present_k_) &&
           all_tensors_ok(present_v_);
}

} // namespace trtmc
