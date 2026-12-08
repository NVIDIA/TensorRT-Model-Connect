/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::zaya {

class Tokenizer {
  public:
    Tokenizer(std::string_view tables, std::int32_t vocab, std::int32_t bos);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<std::int32_t> encode_raw(std::string_view text, std::size_t budget) const;
    std::vector<std::int32_t> encode(std::string_view text, std::size_t budget) const;
    std::int32_t vocabulary_size() const noexcept;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct Tables;
    std::unique_ptr<Tables> tables_;
    std::int32_t bos_;
};

} // namespace trtmc::zaya
