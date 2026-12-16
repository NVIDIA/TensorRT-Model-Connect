/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <vector>

namespace trtmc::inkling2_loop {

struct AttentionMaskSpec {
    std::vector<float> mask;
    std::vector<std::int32_t> rel_dist;
};

// Build causal/sliding attention mask and relative distance tables for one decoder step.
AttentionMaskSpec build_attention_mask_and_distance(std::int32_t seq_pos, std::int32_t cur_len,
                                                    const std::vector<std::int32_t>& pos_ids,
                                                    bool is_sliding, std::int32_t sliding_window);

// Append newly computed KV tokens and trim sliding-window slots to at most `max_past`.
void append_and_trim_kv_cache(std::vector<std::uint16_t>& key, std::vector<std::uint16_t>& value,
                              std::int32_t& cur_len, bool is_sliding, std::int32_t kv_heads,
                              std::int32_t head_dim, std::int32_t max_past,
                              const std::uint16_t* new_k, const std::uint16_t* new_v,
                              std::int32_t t_len);

// Validate engine binding presence, dtype, rank, and static/dynamic axis contract.
// Input axis convention: >=0 exact static dim; -1 requires dynamic; -2 allows dynamic or singleton.
// Output axis convention: >=0 exact static dim; -N (N>=1) accepts -1 or exact profile-max N.
void validate_decoder_binding_shape(const ITrtModule& mod, const char* name, bool is_input,
                                    DType expected_dtype,
                                    const std::vector<std::int64_t>& expected_shape);

// Ensure both prefill and decode modules in a dual-profile pair are still healthy before execution.
void validate_profile_pair_ready(const ITrtModule& prefill, const ITrtModule& decode,
                                 const char* name);

class NativeDecoder {
  public:
    NativeDecoder(IBackend& backend, const BundleReader& reader,
                  const nlohmann::json& decoder_meta);
    ~NativeDecoder();

    NativeDecoder(const NativeDecoder&) = delete;
    NativeDecoder& operator=(const NativeDecoder&) = delete;

    void reset();
    std::int32_t max_chunk() const noexcept;
    std::int32_t capacity() const noexcept;
    std::int32_t hidden_size() const noexcept;
    std::int32_t unpadded_vocab_size() const noexcept;

    // Advance the looped decoder by `token_ids.size()` tokens. Returns unpadded FP32 logits for
    // the last token when `need_logits` is true, else an empty vector.
    std::vector<float> forward(const std::vector<std::int32_t>& token_ids,
                               const std::vector<std::uint8_t>& media_mask,
                               const std::vector<std::uint16_t>& media_vectors, bool need_logits);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::inkling2_loop
