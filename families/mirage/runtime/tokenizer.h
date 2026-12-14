/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace trtmc::mirage {

struct TokenizerData {
    std::vector<std::string> pieces;
    std::vector<std::int32_t> types;
    std::int32_t pad_id{0};
    std::int32_t eos_id{1};
    std::int32_t bos_id{2};
    std::int32_t unk_id{3};
    bool add_dummy_prefix{true};
    bool byte_fallback{true};
};

class MirageDetokenizer {
  public:
    explicit MirageDetokenizer(TokenizerData data);

    std::size_t piece_count() const noexcept { return data_.pieces.size(); }

    std::string
    decode(const std::vector<std::int32_t>& token_ids, std::int32_t ref_base,
           const std::unordered_map<std::int32_t, std::array<std::int32_t, 4>>& ref_bboxes) const;

  private:
    TokenizerData data_;
};

} // namespace trtmc::mirage
