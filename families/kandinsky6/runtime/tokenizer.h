/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace trtmc::kandinsky6 {

struct QwenEncodedPrompt {
    std::vector<std::int32_t> input_ids;      // [full_seq_len], right-padded with pad_token_id
    std::vector<std::int32_t> attention_mask; // [full_seq_len], 1 for valid, 0 for pad
    std::int32_t valid_length{0};
};

struct ClipEncodedPrompt {
    std::vector<std::int32_t> input_ids;      // [max_length], right-padded with eos_token_id
    std::vector<std::int32_t> attention_mask; // [max_length], 1 up through first EOS, 0 after
    std::int32_t eos_index{0};                // first index of max token ID (matches torch.argmax)
};

class QwenBpeTokenizer {
  public:
    QwenBpeTokenizer(std::string_view json_payload, std::int32_t vocab_limit);
    ~QwenBpeTokenizer();
    QwenBpeTokenizer(QwenBpeTokenizer&&) noexcept;
    QwenBpeTokenizer& operator=(QwenBpeTokenizer&&) noexcept;

    std::vector<std::int32_t> encode_raw(std::string_view text, std::size_t max_tokens) const;
    QwenEncodedPrompt encode_templated(std::string_view prompt, std::string_view prompt_template,
                                       std::int32_t full_seq_len, std::int32_t pad_token_id) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ClipBpeTokenizer {
  public:
    ClipBpeTokenizer(std::string_view json_payload, std::int32_t expected_vocab_size,
                     std::int32_t max_length);
    ~ClipBpeTokenizer();
    ClipBpeTokenizer(ClipBpeTokenizer&&) noexcept;
    ClipBpeTokenizer& operator=(ClipBpeTokenizer&&) noexcept;

    ClipEncodedPrompt encode(std::string_view prompt) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::kandinsky6
