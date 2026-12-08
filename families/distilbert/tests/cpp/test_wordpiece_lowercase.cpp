/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/distilbert/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

int main() {
    nlohmann::json config = {
        {"model",
         {{"type", "WordPiece"},
          {"unk_token", "[UNK]"},
          {"vocab",
           {{"[UNK]", 0},
            {"[CLS]", 1},
            {"[SEP]", 2},
            {"i", 3},
            {u8"##\u0307", 4},
            {u8"москва", 5},
            {u8"αθηνα", 6},
            {u8"ß", 7},
            {u8"МОСКВА", 8},
            {"hello", 9}}}}},
        {"normalizer",
         {{"type", "BertNormalizer"},
          {"lowercase", true},
          {"strip_accents", false},
          {"clean_text", true},
          {"handle_chinese_chars", true}}},
        {"pre_tokenizer", {{"type", "BertPreTokenizer"}}},
        {"post_processor",
         {{"type", "BertProcessing"}, {"cls", {"[CLS]", 1}}, {"sep", {"[SEP]", 2}}}}};
    int failures = 0;
    const auto check = [&](const std::string& text, const std::vector<std::int32_t>& expected,
                           bool framed = false) {
        const auto data = config.dump();
        const auto tokenizer = trtmc::CreateWordPieceTokenizer(data.data(), data.size(), framed);
        const auto actual = tokenizer->encode(text);
        if (actual != expected) {
            std::cerr << nlohmann::json(text).dump() << ": expected "
                      << nlohmann::json(expected).dump() << ", got "
                      << nlohmann::json(actual).dump() << '\n';
            ++failures;
        }
    };
    check(u8"МОСКВА", {5});
    check(u8"ΑΘΗΝΑ", {6});
    check(u8"ẞ", {7});
    check(u8"İ", {3, 4});
    check("HELLO", {9});
    check("", {});
    check(u8"МОСКВА", {1, 5, 2}, true);
    config["normalizer"]["strip_accents"] = true;
    check(u8"İ", {3});
    config["normalizer"]["lowercase"] = false;
    config["normalizer"]["strip_accents"] = false;
    check(u8"МОСКВА", {8});
    check(u8"İ", {0});
    check("HELLO", {0});
    return failures == 0 ? 0 : 1;
}
