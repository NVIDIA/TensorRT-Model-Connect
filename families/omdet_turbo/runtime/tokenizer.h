/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace trtmc::omdet_turbo {

struct EncodedText {
    std::vector<std::int32_t> input_ids;
    std::int32_t attention_length{0};
    std::int32_t eos_index{0};
};

class ClipBpeTokenizer {
  public:
    explicit ClipBpeTokenizer(std::string_view json_payload);
    ~ClipBpeTokenizer();

    ClipBpeTokenizer(const ClipBpeTokenizer&) = delete;
    ClipBpeTokenizer& operator=(const ClipBpeTokenizer&) = delete;

    std::int32_t max_length() const noexcept;
    std::int32_t vocab_size() const noexcept;
    EncodedText encode(std::string_view text) const;
    // Encode a pipeline-generated default task prompt, truncating at max_length tokens without
    // enforcing the 8 KiB single-input byte limit used for caller-supplied strings.
    EncodedText encode_generated_task(std::string_view text) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::omdet_turbo
