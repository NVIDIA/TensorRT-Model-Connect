/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::llama4 {

std::vector<std::pair<std::size_t, std::size_t>> o200k_split(std::string_view text);

class Tokenizer {
  public:
    Tokenizer(std::string_view serialized_json, std::int32_t model_vocab_size);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    std::int32_t vocab_size() const noexcept;
    std::int32_t bos_id() const noexcept;
    std::size_t max_token_bytes() const noexcept;
    std::size_t max_added_token_bytes() const noexcept;
    bool contains_added_token(std::string_view text) const;
    bool is_special(std::int32_t id) const noexcept;
    std::optional<std::int32_t> special_token_id(std::string_view literal) const;

    void encode_ordinary(std::string_view text, std::vector<std::int32_t>& out,
                         std::size_t budget) const;
    std::vector<std::int32_t> encode(std::string_view text, std::size_t budget,
                                     bool add_bos = true) const;
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special_tokens = true) const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace trtmc::llama4
