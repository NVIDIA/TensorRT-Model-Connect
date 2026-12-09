/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/distilbert/runtime/tokenizer.h"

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
            {"cafe", 3},
            {u8"cafe\u1abf", 4},
            {"tieng", 5},
            {"viet", 6},
            {u8"ι", 7},
            {u8"ʹ", 8},
            {";", 9},
            {u8"·", 10},
            {u8"가나다", 11},
            {"helloworld", 12},
            {u8"a\U0001e94a\U0001e944", 13},
            {"i", 14},
            {u8"ΐ", 15},
            {u8"tiếng", 16},
            {"I", 17},
            {u8"a\U0001e944\U0001e94a", 18}}}}},
        {"normalizer",
         {{"type", "BertNormalizer"},
          {"lowercase", true},
          {"strip_accents", true},
          {"clean_text", true},
          {"handle_chinese_chars", true}}},
        {"pre_tokenizer", {{"type", "BertPreTokenizer"}}},
        {"post_processor",
         {{"type", "BertProcessing"}, {"cls", {"[CLS]", 1}}, {"sep", {"[SEP]", 2}}}}};
    int failures = 0;
    std::string retained;
    std::string ordered = "a";
    for (int i = 0; i < 4000; ++i) {
        retained += u8"\U0001e944\U0001e945\U0001e94a";
        ordered += u8"\U0001e94a";
    }
    for (int i = 0; i < 4000; ++i)
        ordered += u8"\U0001e944\U0001e945";
    config["model"]["vocab"][ordered] = 19;
    config["model"]["vocab"][ordered + "b"] = 20;
    config["model"]["max_input_chars_per_word"] = 12003;
    auto check = [&](const std::string& text, std::vector<int32_t> expected, bool framed) {
        const auto data = config.dump();
        const auto tokenizer = trtmc::CreateWordPieceTokenizer(data.data(), data.size(), framed);
        if (framed) {
            expected.insert(expected.begin(), 1);
            expected.push_back(2);
        }
        const auto actual = tokenizer->encode(text);
        if (actual != expected) {
            std::cerr << "FAIL: " << nlohmann::json(text).dump() << " expected "
                      << nlohmann::json(expected).dump() << " got " << nlohmann::json(actual).dump()
                      << '\n';
            ++failures;
        }
    };
    for (bool framed : {false, true}) {
        check(u8"TIẾNG VIỆT", {5, 6}, framed);
        check(u8"ΐ", {7}, framed);
        check(u8"ʹ", {8}, framed);
        check(u8";", {9}, framed);
        check(u8"·", {10}, framed);
        check(u8"가나다", {11}, framed);
        check(u8"hello\u05b0\u064eworld", {12}, framed);
        check(u8"cafe\u1abf", {4}, framed);
        check(u8"a\U0001e944\U0001e94a", {13}, framed);
        std::string marks;
        for (int i = 0; i < 4000; ++i)
            marks += u8"\u0315\u0321";
        check("a" + marks + u8"\U0001e944\U0001e94a", {13}, framed);
        check("a" + retained, {19}, framed);
        check("a" + retained + "b", {20}, framed);
        check(u8"a\U0001e944\u034f\U0001e94a", {18}, framed);
        config["normalizer"]["lowercase"] = false;
        check(u8"İ", {17}, framed);
        config["normalizer"]["strip_accents"] = false;
        check(u8"ΐ", {15}, framed);
        check(u8"tiếng", {16}, framed);
        config["normalizer"]["strip_accents"] = true;
        config["normalizer"]["lowercase"] = true;
    }
    return failures == 0 ? 0 : 1;
}
