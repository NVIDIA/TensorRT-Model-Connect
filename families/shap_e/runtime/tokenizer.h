/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

namespace trtmc::shap_e {

inline constexpr int kTextLength = 77;
inline constexpr int kVocabSize = 49408;
inline constexpr int kBeginText = 49406;
inline constexpr int kEndText = 49407;
inline constexpr std::size_t kMaxTextBytes = 4096;

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    ~Tokenizer();
    std::array<std::int32_t, kTextLength> encode(std::string_view text) const;

  private:
    struct Data;
    std::unique_ptr<Data> data_;
};

} // namespace trtmc::shap_e
