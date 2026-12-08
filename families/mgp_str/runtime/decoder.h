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

namespace trtmc::mgp_str {

struct DecodedOutput {
    std::string generated_text;
    float score{0.0F};
    std::string char_pred;
    std::string bpe_pred;
    std::string wp_pred;
};

// UTF-8 decoder replacing each maximal ill-formed subpart with U+FFFD.
std::string utf8_replace_invalid(std::string_view bytes);

// Multi-granularity prediction fusion matching MgpstrProcessor.batch_decode.
class MultiGranularityDecoder {
  public:
    MultiGranularityDecoder(std::vector<std::string> char_tokens,
                            std::vector<std::string> bpe_tokens,
                            std::vector<std::string> wp_tokens);

    std::size_t char_vocab_size() const noexcept { return char_tokens_.size(); }
    std::size_t bpe_vocab_size() const noexcept { return bpe_bytes_.size(); }
    std::size_t wp_vocab_size() const noexcept { return wp_tokens_.size(); }

    std::string decode_char_ids(const std::vector<std::int32_t>& ids) const;
    std::string decode_bpe_ids(const std::vector<std::int32_t>& ids) const;
    std::string decode_wp_ids(const std::vector<std::int32_t>& ids) const;

    DecodedOutput decode_logits(const float* char_logits, const float* bpe_logits,
                                const float* wp_logits, std::int32_t max_token_length) const;

  private:
    std::vector<std::string> char_tokens_;
    std::vector<std::string> bpe_bytes_;
    std::vector<bool> bpe_literal_;
    std::vector<std::string> wp_tokens_;
};

} // namespace trtmc::mgp_str
