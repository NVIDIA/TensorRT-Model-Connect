/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/megatron_bert/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trtmc::megatron_bert::CreateWordPieceTokenizer;

auto make_tokenizer(const nlohmann::json& config, int32_t vocab_limit = 16) {
    const auto text = config.dump();
    return CreateWordPieceTokenizer(text.data(), text.size(), vocab_limit);
}

template <class Callback>
void require_rejected(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("WordPiece accepted unsupported input");
}

} // namespace

int main() {
    try {
        const auto config = nlohmann::json::parse(R"({
          "model": {
            "type": "WordPiece", "vocab": {"[UNK]": 0, "A": 1, "##b": 2, "[MASK]": 3, "": 4},
            "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "unk_token": "[UNK]"
          },
          "normalizer": {
            "type": "BertNormalizer", "lowercase": false, "strip_accents": null,
            "clean_text": true, "handle_chinese_chars": true
          },
          "pre_tokenizer": {"type": "BertPreTokenizer"},
          "padding": null, "truncation": null,
          "added_tokens": [
            {"id": 0, "content": "[UNK]", "special": true, "single_word": false,
             "normalized": false, "lstrip": false, "rstrip": false},
            {"id": 3, "content": "[MASK]", "special": true, "single_word": false,
             "normalized": false, "lstrip": false, "rstrip": false}
          ]
        })");
        require_rejected([&] { make_tokenizer(config, -1); });
        const auto tokenizer = make_tokenizer(config);
        if (tokenizer->encode("Ab [MASK] ab") != std::vector<int32_t>{1, 2, 3, 0})
            throw std::runtime_error("WordPiece changed the expected cased or special token IDs");

        auto no_clean = config;
        no_clean["normalizer"]["clean_text"] = false;
        const auto unclean_tokenizer = make_tokenizer(no_clean);
        if (unclean_tokenizer->encode("A\u0085A") != std::vector<int32_t>{1, 1} ||
            tokenizer->encode("A\u0085A") != std::vector<int32_t>{0})
            throw std::runtime_error("WordPiece changed U+0085 whitespace handling");
        if (tokenizer->encode("A\U0002B820") != std::vector<int32_t>{0} ||
            tokenizer->encode("A\U0002B920") != std::vector<int32_t>{1, 0} ||
            tokenizer->encode("A\U0002B81F") != std::vector<int32_t>{1, 0})
            throw std::runtime_error("WordPiece changed the reference CJK range boundaries");

        // A missing [UNK] must not be searched across the suffix after each [MASK].
        constexpr size_t repeats = 1000000;
        std::string repeated;
        repeated.reserve(repeats * 6);
        for (size_t i = 0; i < repeats; ++i)
            repeated += "[MASK]";
        if (tokenizer->encode(repeated) != std::vector<int32_t>(repeats, 3))
            throw std::runtime_error("WordPiece changed repeated special-token order");

        for (const std::string invalid :
             {"\xC2"
              "A",
              "\xED\xA0\x80", "\xE0\x80\x80", "\xF4\x90\x80\x80", "\xE0\xA0"}) {
            require_rejected([&] { tokenizer->encode(invalid); });
        }

        auto malformed = config;
        malformed["model"]["vocab"]["A"] = 0;
        require_rejected([&] { make_tokenizer(malformed); });
        malformed = config;
        malformed["model"]["vocab"]["A"] = 1.5;
        require_rejected([&] { make_tokenizer(malformed); });
        malformed = config;
        malformed["model"]["vocab"]["A"] = 400;
        require_rejected([&] { make_tokenizer(malformed); });
        malformed = config;
        malformed["normalizer"] = nullptr;
        require_rejected([&] { make_tokenizer(malformed); });
        malformed = config;
        malformed["pre_tokenizer"]["type"] = "Whitespace";
        require_rejected([&] { make_tokenizer(malformed); });
        malformed = config;
        malformed["added_tokens"][1]["lstrip"] = true;
        require_rejected([&] { make_tokenizer(malformed); });
        malformed = config;
        malformed["added_tokens"][1]["id"] = 2;
        require_rejected([&] { make_tokenizer(malformed); });
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
