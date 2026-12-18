/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Qwen38PrefillRunner: drives the multi-token prefill engine. One call
// consumes up to chunk_len() prompt tokens with batched GEMMs, instead of one
// single-token decoder step per token.
//
// It shares the main model's Qwen38HybridState (KV cache + DeltaNet conv/ssm
// state) with the decoder: the prefill engine reads the same cache_k/v and
// conv/ssm state buffers and writes its conv/ssm results into the state's own
// "present" buffers, so a plain recurrent-state advance(n) commits them. Its
// K/V outputs have chunk_len() rows per layer and go to private scratch; only
// the first n (valid) rows are appended to the cache.
//
// The last chunk of a prompt may be partial (n < chunk_len()). The engine
// takes valid_len=n and keeps padding rows from touching the recurrent state,
// so no special handling is needed here beyond passing n.
//
// With a native KV cache (Qwen38KvCacheLayout, runtime.json kv_native) the engine writes the K/V
// rows into the cache itself and reads only the filled rows: the runner passes cache_write_idx (the
// position) and kv_len (position + rows) instead of an attention mask, binds only the cache
// inputs (the cache outputs alias them), keeps no K/V scratch, and only moves the cache position
// afterwards.
//
// A dynamic engine whose cache_k/cache_v inputs are dynamic too takes only the filled rows of
// the cache: each call binds them with shape (position, kv_dim) on the same buffers, and the
// attention mask is (rows, position + rows), so attention covers the filled positions plus the
// new rows, not the whole cache capacity.
//
// `decode_module` is a second context of the same engine, set to its one-token optimization profile
// (decoder_engine_layout "dual_profile"): a call of one row runs on it, every other call on
// `module`.
// Both bind the same state buffers.
//
// A dynamic engine (`dynamic` constructor flag) takes any row count
// 1 <= n <= chunk_len() directly: token_ids/position_id/attention_mask are
// shaped for n rows, there are no padding rows, and chunk_len() is only the
// largest call. A prompt longer than chunk_len() is still fed in chunks of
// chunk_len() plus a shorter last chunk, as for a static engine.

#include "families/qwen3_8/runtime/hybrid_state.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc {

// Request-owned visual rows and provider MRoPE coordinates. Byte storage preserves
// the decoder precision; a row is substituted only at its matching prompt token.
struct Qwen38MediaPrompt {
    std::vector<std::array<int32_t, 3>> positions;
    std::vector<int32_t> feature_rows; // -1 for text, otherwise a row in features
    std::vector<uint8_t> features;
    DType dtype{DType::kFloat16};
    int32_t hidden_size{0};
    int32_t decode_position{0}; // next logical position, independent of KV length
};

class Qwen38PrefillRunner {
  public:
    Qwen38PrefillRunner(std::unique_ptr<ITrtModule> module, Qwen38HybridState& state,
                        int32_t chunk_len, int32_t hidden_size, int32_t vocab_size,
                        cudaStream_t stream, bool dynamic = false,
                        std::unique_ptr<ITrtModule> decode_module = nullptr);

    // Bind the shared state's buffers and this runner's scratch to the engine.
    // Call once per generation, after the state is reset. Does not touch the
    // KV cache's position-input bookkeeping (unlike Qwen38KvCache::bind_to).
    void bind_state();

    int32_t chunk_len() const { return chunk_len_; }
    bool dynamic() const { return dynamic_; }
    bool has_media_inputs() const { return media_inputs_; }
    int32_t media_hidden_size() const { return media_hidden_size_; }
    DType media_dtype() const { return media_dtype_; }
    void sync();

    // True if a chunk of n tokens still fits in the KV cache.
    bool fits(int32_t n) const;

    // Process tokens[0, n) (1 <= n <= chunk_len()) as the next n positions of
    // the sequence, then commit KV and recurrent state. `logits` receives the
    // vocab-sized logits of the LAST token. If hidden_rows is non-null it
    // receives n * hidden_size final-normed hidden states, one row per token.
    void run_chunk(const int32_t* tokens, int32_t n, std::vector<float>& logits,
                   std::vector<float>* hidden_rows = nullptr,
                   const Qwen38MediaPrompt* media_prompt = nullptr);

  private:
    std::unique_ptr<ITrtModule> module_;
    std::unique_ptr<ITrtModule> decode_module_; // one-token profile; null without one
    Qwen38HybridState& state_;
    cudaStream_t stream_;
    int32_t chunk_len_;
    int32_t hidden_size_;
    int32_t vocab_size_;
    bool dynamic_;
    bool dynamic_cache_{false}; // cache_k/cache_v are bound with the filled length each call
    bool native_{false};        // the KV cache is updated in place by the engine
    bool media_inputs_{false};
    int32_t media_hidden_size_{0};
    DType media_dtype_{DType::kFloat16};
    std::size_t visual_row_bytes_{0};

    std::vector<DeviceTensor> present_k_;
    std::vector<DeviceTensor> present_v_;

    std::vector<int32_t> tokens_buf_;
    std::vector<int32_t> positions_buf_;
    std::vector<float> mask_buf_;
    std::vector<uint8_t> visual_buf_;
    std::vector<int32_t> use_visual_buf_;
    std::vector<int32_t> offsets_buf_;
    void* logits_ptr_{nullptr};
    void* decode_logits_ptr_{nullptr};
    void* hidden_ptr_{nullptr};
    bool bound_{false};

    void bind_module_state(ITrtModule& module);
};

} // namespace trtmc
