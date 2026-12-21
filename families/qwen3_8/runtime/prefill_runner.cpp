/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen3_8/runtime/prefill_runner.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

namespace trtmc {

namespace {
constexpr float kMaskedScore = -1.0e4F;

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Qwen38PrefillRunner: ") + what + ": " +
                                 cudaGetErrorString(status));
}

void validate_media_rows(const ITrtModule& module, const TensorInfo& input, int64_t expected_cols,
                         int32_t min_rows, int32_t max_rows) {
    if (input.shape.size() != 2 || input.shape[1] != expected_cols)
        throw std::runtime_error("Qwen38PrefillRunner: media input '" + input.name +
                                 "' has invalid shape");
    if (input.shape[0] >= 0) {
        if (min_rows != max_rows || input.shape[0] != min_rows)
            throw std::runtime_error("Qwen38PrefillRunner: static media input '" + input.name +
                                     "' row dimension does not match required range");
        return;
    }
    const auto p_min =
        module.input_profile_shape(input.name, module.profile_idx(), ProfileShapeSelector::kMin);
    const auto p_max =
        module.input_profile_shape(input.name, module.profile_idx(), ProfileShapeSelector::kMax);
    if (p_min.size() != 2 || p_max.size() != 2 || p_min[1] != expected_cols ||
        p_max[1] != expected_cols || p_min[0] <= 0 || p_min[0] > min_rows || p_max[0] < max_rows)
        throw std::runtime_error("Qwen38PrefillRunner: media input '" + input.name +
                                 "' profile bounds do not cover required row range");
}

bool inspect_media_contract(const ITrtModule& module, int32_t& hidden_size, DType& dtype,
                            int32_t min_rows, int32_t max_rows, bool validate_rows) {
    int media_bindings = 0;
    for (const auto& input : module.input_info()) {
        if (input.name == "visual_embedding") {
            if (input.shape.size() != 2 || input.shape[1] <= 0 || input.shape[1] > INT32_MAX ||
                (input.dtype != DType::kFloat16 && input.dtype != DType::kBFloat16 &&
                 input.dtype != DType::kFloat32))
                throw std::runtime_error(
                    "Qwen38PrefillRunner: media visual_embedding has invalid geometry/dtype");
            if (validate_rows)
                validate_media_rows(module, input, input.shape[1], min_rows, max_rows);
            hidden_size = static_cast<int32_t>(input.shape[1]);
            dtype = input.dtype;
            ++media_bindings;
        } else if (input.name == "use_visual_embedding") {
            if (input.shape.size() != 2 || input.shape[1] != 1 || input.dtype != DType::kInt32)
                throw std::runtime_error(
                    "Qwen38PrefillRunner: media use_visual_embedding has invalid metadata");
            if (validate_rows)
                validate_media_rows(module, input, 1, min_rows, max_rows);
            ++media_bindings;
        } else if (input.name == "rotary_position_offsets") {
            if (input.shape.size() != 2 || input.shape[1] != 3 || input.dtype != DType::kInt32)
                throw std::runtime_error(
                    "Qwen38PrefillRunner: media rotary_position_offsets has invalid metadata");
            if (validate_rows)
                validate_media_rows(module, input, 3, min_rows, max_rows);
            ++media_bindings;
        }
    }
    if (media_bindings != 0 && media_bindings != 3)
        throw std::runtime_error("Qwen38PrefillRunner: incomplete media input contract");
    return media_bindings == 3;
}
} // namespace

Qwen38PrefillRunner::Qwen38PrefillRunner(std::unique_ptr<ITrtModule> module,
                                         Qwen38HybridState& state, int32_t chunk_len,
                                         int32_t hidden_size, int32_t vocab_size,
                                         cudaStream_t stream, bool dynamic,
                                         std::unique_ptr<ITrtModule> decode_module)
    : module_(std::move(module)), decode_module_(std::move(decode_module)), state_(state),
      stream_(stream), chunk_len_(chunk_len), hidden_size_(hidden_size), vocab_size_(vocab_size),
      dynamic_(dynamic) {
    if (!module_ || !module_->ok())
        throw std::runtime_error("Qwen38PrefillRunner: invalid prefill module");
    if (chunk_len_ < 2)
        throw std::runtime_error("Qwen38PrefillRunner: chunk_len must be >= 2");
    if (decode_module_ && (!decode_module_->ok() || !dynamic_))
        throw std::runtime_error(
            "Qwen38PrefillRunner: the decode profile needs a dynamic prefill engine");

    const Qwen38KvCache& kv = *state_.kv_cache();
    native_ = kv.native();
    present_k_.reserve(static_cast<std::size_t>(kv.num_layers()));
    present_v_.reserve(static_cast<std::size_t>(kv.num_layers()));
    // A native KV cache is written by the engine: no K/V scratch.
    for (int32_t i = 0; i < (native_ ? 0 : kv.num_layers()); ++i) {
        present_k_.emplace_back(std::vector<int64_t>{chunk_len_, kv.kv_dim()}, kv.dtype(), stream_);
        present_v_.emplace_back(std::vector<int64_t>{chunk_len_, kv.kv_dim()}, kv.dtype(), stream_);
        if (!present_k_.back().ok() || !present_v_.back().ok())
            throw std::runtime_error("Qwen38PrefillRunner: failed to allocate present K/V scratch");
    }
    dynamic_cache_ = module_->has_input("cache_k_0") && module_->input_is_dynamic("cache_k_0");
    media_inputs_ =
        inspect_media_contract(*module_, media_hidden_size_, media_dtype_, 1, chunk_len_, dynamic_);
    if (media_inputs_) {
        if (!dynamic_)
            throw std::runtime_error(
                "Qwen38PrefillRunner: media prefill requires a dynamic prefill engine");
        if (decode_module_) {
            int32_t decode_hidden = 0;
            DType decode_dtype = DType::kFloat16;
            const bool decode_media =
                inspect_media_contract(*decode_module_, decode_hidden, decode_dtype, 1, 1, true);
            if (!decode_media || decode_hidden != media_hidden_size_ ||
                decode_dtype != media_dtype_)
                throw std::runtime_error(
                    "Qwen38PrefillRunner: prefill and decode profile media contracts disagree");
        }
        visual_row_bytes_ = static_cast<std::size_t>(media_hidden_size_) * dtype_size(media_dtype_);
    } else if (decode_module_) {
        int32_t decode_hidden = 0;
        DType decode_dtype = DType::kFloat16;
        if (inspect_media_contract(*decode_module_, decode_hidden, decode_dtype, 1, 1, false))
            throw std::runtime_error(
                "Qwen38PrefillRunner: prefill and decode profile media contracts disagree");
    }
    tokens_buf_.resize(static_cast<std::size_t>(chunk_len_));
    positions_buf_.resize(static_cast<std::size_t>(chunk_len_));
}

void Qwen38PrefillRunner::sync() {
    if (module_)
        module_->sync();
    if (decode_module_)
        decode_module_->sync();
}

void Qwen38PrefillRunner::bind_state() {
    bind_module_state(*module_);
    if (decode_module_)
        bind_module_state(*decode_module_);
    bound_ = true;
}

void Qwen38PrefillRunner::bind_module_state(ITrtModule& module) {
    Qwen38KvCache& kv = *state_.kv_cache();
    Qwen38RecurrentState& ssm = *state_.recurrent_state();

    for (int32_t i = 0; i < kv.num_layers(); ++i) {
        const auto suffix = "_" + std::to_string(i);
        const auto li = static_cast<std::size_t>(i);
        module.bind_external("cache_k" + suffix, kv.cache_k(i).data());
        module.bind_external("cache_v" + suffix, kv.cache_v(i).data());
        if (native_) // the updated-cache outputs alias the cache inputs, bound with them
            continue;
        module.bind_external("present_k" + suffix, present_k_[li].data());
        module.bind_external("present_v" + suffix, present_v_[li].data());
    }
    for (int32_t i = 0; i < ssm.num_layers(); ++i) {
        const auto suffix = "_" + std::to_string(i);
        module.bind_external("conv_state" + suffix, ssm.state_ptr(0, i));
        module.bind_external("ssm_state" + suffix, ssm.state_ptr(1, i));
        module.bind_external("present_conv" + suffix, ssm.present_ptr(0, i));
        module.bind_external("present_ssm" + suffix, ssm.present_ptr(1, i));
    }
}

bool Qwen38PrefillRunner::fits(int32_t n) const {
    return state_.kv_cache()->position() + n <= state_.kv_cache()->max_length();
}

void Qwen38PrefillRunner::run_chunk(const int32_t* tokens, int32_t n, std::vector<float>& logits,
                                    std::vector<float>* hidden_rows,
                                    const Qwen38MediaPrompt* media_prompt) {
    if (!bound_)
        throw std::runtime_error("Qwen38PrefillRunner: bind_state() must be called first");
    if (n < 1 || n > chunk_len_)
        throw std::runtime_error("Qwen38PrefillRunner::run_chunk: n out of range");
    Qwen38KvCache& kv = *state_.kv_cache();
    Qwen38RecurrentState& ssm = *state_.recurrent_state();
    if (!fits(n))
        throw std::runtime_error("Qwen38PrefillRunner::run_chunk: chunk exceeds KV cache length");

    const int32_t pos0 = kv.position();
    const int32_t max_len = kv.max_length();
    // A static engine always takes chunk_len_ rows; a dynamic one takes exactly n.
    const int32_t rows = dynamic_ ? n : chunk_len_;
    // Columns of the mask: the cache part (all of it for a static cache, the filled rows
    // for a dynamic one) followed by the chunk's own rows.
    const int32_t cache_cols = dynamic_cache_ ? pos0 : max_len;
    const int32_t kv_len = cache_cols + rows;

    // Rows >= n are padding (static engine only): any token id / position works
    // because the engine keeps them out of the recurrent state and the runtime
    // never commits their K/V rows. Pad with the last real token and consecutive
    // positions.
    for (int32_t i = 0; i < rows; ++i) {
        tokens_buf_[static_cast<std::size_t>(i)] = tokens[std::min(i, n - 1)];
        positions_buf_[static_cast<std::size_t>(i)] = pos0 + i;
    }

    // Additive mask (rows, cache_cols + rows): visible cache prefix [0, pos0),
    // then causal over the chunk's own rows.
    if (!native_) {
        mask_buf_.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(kv_len),
                         kMaskedScore);
        for (int32_t i = 0; i < rows; ++i) {
            float* row =
                mask_buf_.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(kv_len);
            std::fill(row, row + pos0, 0.0F);
            std::fill(row + cache_cols, row + cache_cols + i + 1, 0.0F);
        }
    }

    int32_t valid_len = n;
    int32_t write_idx = pos0;      // native KV cache: where this call's rows go, and how many rows
    int32_t kv_rows = pos0 + rows; // attention reads (filled + new)
    TensorMap inputs;
    {
        Tensor t;
        t.data = tokens_buf_.data();
        t.shape = {rows};
        t.dtype = DType::kInt32;
        inputs["token_ids"] = t;
        t.data = positions_buf_.data();
        inputs["position_id"] = t;
        t.data = &valid_len;
        t.shape = {1};
        inputs["valid_len"] = t;
        if (native_) {
            t.dtype = DType::kInt32;
            t.shape = {1};
            t.data = &write_idx;
            inputs["cache_write_idx"] = t;
            t.data = &kv_rows;
            inputs["kv_len"] = t;
        } else {
            t.data = mask_buf_.data();
            t.shape = {rows, kv_len};
            t.dtype = DType::kFloat32;
            inputs["attention_mask"] = t;
        }
        if (media_inputs_) {
            visual_buf_.assign(static_cast<std::size_t>(rows) * visual_row_bytes_, 0);
            use_visual_buf_.assign(static_cast<std::size_t>(rows), 0);
            offsets_buf_.assign(static_cast<std::size_t>(rows) * 3, 0);
            if (media_prompt != nullptr) {
                if (media_prompt->hidden_size != media_hidden_size_ ||
                    media_prompt->dtype != media_dtype_ ||
                    media_prompt->feature_rows.size() != media_prompt->positions.size())
                    throw std::invalid_argument(
                        "Qwen38PrefillRunner: media prompt metadata does not match engine");
                const std::size_t total_feature_rows =
                    visual_row_bytes_ > 0 ? media_prompt->features.size() / visual_row_bytes_ : 0;
                const auto prompt_len = media_prompt->positions.size();
                const int32_t decode_delta =
                    media_prompt->decode_position - static_cast<int32_t>(prompt_len);
                for (int32_t i = 0; i < rows; ++i) {
                    const int32_t pos = pos0 + i;
                    const auto u_pos = static_cast<std::size_t>(pos);
                    const auto u_row = static_cast<std::size_t>(i);
                    if (u_pos < prompt_len) {
                        for (int axis = 0; axis < 3; ++axis)
                            offsets_buf_[u_row * 3 + static_cast<std::size_t>(axis)] =
                                media_prompt->positions[u_pos][static_cast<std::size_t>(axis)] -
                                pos;
                        const int32_t feature_row = media_prompt->feature_rows[u_pos];
                        if (feature_row < -1 ||
                            (feature_row >= 0 &&
                             static_cast<std::size_t>(feature_row) >= total_feature_rows))
                            throw std::invalid_argument(
                                "Qwen38PrefillRunner: media prompt feature row out of bounds");
                        if (feature_row >= 0) {
                            use_visual_buf_[u_row] = 1;
                            std::memcpy(visual_buf_.data() + u_row * visual_row_bytes_,
                                        media_prompt->features.data() +
                                            static_cast<std::size_t>(feature_row) *
                                                visual_row_bytes_,
                                        visual_row_bytes_);
                        }
                    } else {
                        for (int axis = 0; axis < 3; ++axis)
                            offsets_buf_[u_row * 3 + static_cast<std::size_t>(axis)] = decode_delta;
                    }
                }
            }
            inputs["visual_embedding"] =
                Tensor{visual_buf_.data(), {rows, media_hidden_size_}, media_dtype_};
            inputs["use_visual_embedding"] =
                Tensor{use_visual_buf_.data(), {rows, 1}, DType::kInt32};
            inputs["rotary_position_offsets"] =
                Tensor{offsets_buf_.data(), {rows, 3}, DType::kInt32};
        }
    }

    if (dynamic_cache_) {
        // Same buffers, only the first pos0 rows: the cache is row-major, so they are contiguous.
        const std::vector<int64_t> cache_shape{pos0, static_cast<int64_t>(kv.kv_dim())};
        for (int32_t i = 0; i < kv.num_layers(); ++i) {
            const auto suffix = "_" + std::to_string(i);
            module_->bind_external("cache_k" + suffix, kv.cache_k(i).data(), cache_shape);
            module_->bind_external("cache_v" + suffix, kv.cache_v(i).data(), cache_shape);
        }
    }
    // One row runs on the one-token profile when the engine has one.
    const bool on_decode_profile = decode_module_ != nullptr && n == 1 && hidden_rows == nullptr;
    ITrtModule& module = on_decode_profile ? *decode_module_ : *module_;
    void*& logits_ptr = on_decode_profile ? decode_logits_ptr_ : logits_ptr_;
    module.forward_async(inputs);
    module.sync();

    if (logits_ptr == nullptr) {
        logits_ptr = module.device_ptr("logits");
        if (logits_ptr == nullptr)
            throw std::runtime_error("Qwen38PrefillRunner: prefill module has no 'logits' output");
    }
    logits.resize(static_cast<std::size_t>(vocab_size_));
    check_cuda(cudaMemcpy(logits.data(), logits_ptr, logits.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "failed to copy logits");

    if (hidden_rows != nullptr) {
        if (hidden_ptr_ == nullptr) {
            hidden_ptr_ = module.device_ptr("hidden_states");
            if (hidden_ptr_ == nullptr)
                throw std::runtime_error(
                    "Qwen38PrefillRunner: prefill module has no 'hidden_states' output");
        }
        hidden_rows->resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden_size_));
        check_cuda(cudaMemcpy(hidden_rows->data(), hidden_ptr_, hidden_rows->size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "failed to copy hidden states");
    }

    if (native_) { // the engine wrote the K/V rows; only the position moves
        kv.set_position(pos0 + n);
        ssm.advance(n);
        return;
    }
    std::vector<const void*> pk;
    std::vector<const void*> pv;
    pk.reserve(present_k_.size());
    pv.reserve(present_v_.size());
    for (std::size_t i = 0; i < present_k_.size(); ++i) {
        pk.push_back(present_k_[i].data());
        pv.push_back(present_v_[i].data());
    }
    kv.append_prefill_kv(pk, pv, n);
    ssm.advance(n);
}

} // namespace trtmc
