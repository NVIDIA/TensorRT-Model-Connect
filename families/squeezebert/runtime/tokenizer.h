/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::squeezebert {

class Tokenizer {
  public:
    Tokenizer(const nlohmann::json& json, int32_t vocab_size, int32_t pad_id);
    std::vector<int32_t> encode(std::string_view text, std::size_t max_tokens) const;

  private:
    void append_word(const std::u32string& word, std::size_t limit,
                     std::vector<int32_t>& ids) const;
    void append_text(std::string_view text, std::size_t limit, std::vector<int32_t>& ids) const;

    std::unordered_map<std::u32string, int32_t> vocab_;
    int32_t cls_id_{};
    int32_t sep_id_{};
    int32_t unk_id_{};
};

} // namespace trtmc::squeezebert
