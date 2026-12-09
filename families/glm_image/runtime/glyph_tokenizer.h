/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::glm_image {

// Extracts quoted glyph text spans matching GlmImagePipeline.get_glyph_texts:
// single quotes ('...'), curly double quotes (\u201c...\u201d), straight double quotes ("..."),
// and CJK corner brackets (\u300c...\u300d). Returns {""} when no quoted span matches.
std::vector<std::string> extract_glyph_texts(std::string_view prompt);

// Encodes one glyph string using ByT5Tokenizer semantics (special tokens + UTF-8 bytes + offset 3
// + trailing EOS 1), truncated to max_sequence_length (always ending with EOS).
std::vector<std::int32_t> encode_byt5_string(std::string_view text,
                                             std::int32_t max_sequence_length,
                                             std::int32_t vocab_size);

// Applies GlmImagePipeline._get_glyph_embeds tokenization across all extracted glyph spans,
// including the upstream odd/even leading pad_token_id rule.
std::vector<std::vector<std::int32_t>> encode_glyph_prompt(std::string_view prompt,
                                                           std::int32_t max_sequence_length,
                                                           std::int32_t vocab_size,
                                                           std::int32_t pad_token_id);

// Computes bidirectional T5 relative position bucket indices [seq_len * seq_len] matching
// transformers.models.t5.modeling_t5.T5Attention._relative_position_bucket.
std::vector<std::int32_t> compute_t5_relative_buckets(std::int32_t seq_len,
                                                      std::int32_t num_buckets,
                                                      std::int32_t max_distance);

} // namespace trtmc::glm_image
