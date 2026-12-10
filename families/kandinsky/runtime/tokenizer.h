/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::kandinsky {

inline constexpr int kTextLength = 77;
inline constexpr int kVocabSize = 49408;
inline constexpr int kBeginText = 49406;
inline constexpr int kEndText = 49407;
inline constexpr std::size_t kMaxTextBytes = 4096;

struct TextInput {
    std::array<std::int32_t, kTextLength> ids;
    std::int32_t eos_index;
    std::int32_t length;
};

class ClipTokenizer {
  public:
    explicit ClipTokenizer(std::string_view json);
    ~ClipTokenizer();
    TextInput encode(std::string_view text) const;

  private:
    struct Data;
    std::unique_ptr<Data> data_;
};

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual std::vector<std::int32_t> encode(const std::string& text) const = 0;
    virtual std::string decode(const std::vector<std::int32_t>& ids) const = 0;
    virtual std::int32_t id_for_token(std::string_view token) const = 0;
    virtual std::string token_for_id(std::int32_t id) const = 0;
};

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* tokenizer_json_data,
                                                   std::size_t tokenizer_json_size,
                                                   bool add_special_tokens = true);

struct DecoderTokens {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> positions;
    std::vector<float> keep;
};

DecoderTokens encode_decoder_tokens(const ITokenizer& tokenizer, std::string_view prompt,
                                    int length);

} // namespace trtmc::kandinsky
