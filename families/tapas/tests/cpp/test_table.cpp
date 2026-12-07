/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/tapas/runtime/table.h"
#include "families/tapas/runtime/tokenizer.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::tapas;

void check(bool pass) {
    if (!pass)
        throw std::runtime_error("TAPAS table contract check failed");
}

void test_token_types() {
    const auto encode = [](const std::string& value) {
        if (value == "10" || value == "20")
            return std::vector<std::int32_t>{7, 8};
        return std::vector<std::int32_t>{42};
    };
    const std::string input =
        R"({"columns":["City","Count"],"rows":[["Berlin","10"],["Paris","20"]]})";
    const Limits limits{16, 64, 32, 100};
    const auto features = prepare("Above 10?", input, limits, {1, 2, 3}, encode);
    check(features.active == 11);
    check(features.position_ids ==
          std::vector<std::int32_t>{0, 1, 2, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0});
    check(features.types[1][7] == 2 && features.types[2][7] == 1);
    check(features.types[4][7] == 1 && features.types[5][7] == 2);
    check(features.types[6][7] == 1 && features.types[6][10] == 2);
    check(features.attention_bias[10] == 0.0F && features.attention_bias[11] < -1000.0F);
}

void test_invalid_wordpiece_vocabulary() {
    const std::string duplicate_id = R"({
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
        "max_input_chars_per_word":100,"vocab":{"[UNK]":0,"word":0,"a":2,"b":3,"c":4,"d":5}},
        "normalizer":{"type":"BertNormalizer","lowercase":true,"clean_text":true,
        "handle_chinese_chars":true,"strip_accents":null},
        "pre_tokenizer":{"type":"BertPreTokenizer"},"added_tokens":[],"post_processor":null
    })";
    try {
        (void)CreateWordPieceTokenizer(duplicate_id, 6, R"({"ranges":[],"mappings":[]})");
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("duplicate WordPiece ID accepted");
}

void test_unicode_wordpiece_and_literal_specials() {
    using Json = nlohmann::json;
    const std::array<std::string, 6> special{"[PAD]", "[UNK]",  "[CLS]",
                                             "[SEP]", "[MASK]", "[EMPTY]"};
    Json vocab = {{"łodz", 6}};
    Json added = Json::array();
    for (std::size_t i = 0; i < special.size(); ++i) {
        vocab[special[i]] = i;
        added.push_back({
            {"content", special[i]},
            {"id", i},
            {"normalized", false},
            {"special", true},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
        });
    }
    const Json config = {
        {"model",
         {{"type", "WordPiece"},
          {"unk_token", "[UNK]"},
          {"continuing_subword_prefix", "##"},
          {"max_input_chars_per_word", 100},
          {"vocab", vocab}}},
        {"normalizer",
         {{"type", "BertNormalizer"},
          {"lowercase", true},
          {"clean_text", true},
          {"handle_chinese_chars", true},
          {"strip_accents", nullptr}}},
        {"pre_tokenizer", {{"type", "BertPreTokenizer"}}},
        {"post_processor", nullptr},
        {"added_tokens", added},
    };
    const auto tokenizer = CreateWordPieceTokenizer(
        config.dump(), 7,
        R"({"ranges":[[32,32,1]],"mappings":[[68,"d"],[211,"o"],[321,"ł"],[377,"z"]]})");
    check(tokenizer->encode("ŁÓDŹ [MASK]") == std::vector<std::int32_t>{6, 4});
}

void test_duplicate_table_key() {
    const auto encode = [](const std::string&) { return std::vector<std::int32_t>{42}; };
    try {
        (void)prepare("Which city?",
                      R"({"columns":["Name"],"rows":[["Berlin"]],"rows":[["Paris"]]})",
                      {16, 64, 32, 100}, {1, 2, 3}, encode);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("duplicate table key accepted");
}

void test_decode() {
    Features features;
    features.columns = {"City", "Count"};
    features.rows = {{"Berlin", "10"}, {"Paris", "20"}};
    features.active = 9;
    features.types[1] = {0, 1, 2, 1, 2, 2, 1, 2, 2};
    features.types[2] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
    const std::vector<float> cells = {-1, 1, 1, 1, 2, 2, 1, -2, -2};
    const std::vector<float> columns = {0, 2, 5, 2, 9, 9, 2, 5, 5};
    check(answer(features, cells, columns, std::array<float, 4>{0, 1, 0, 0}) == "SUM > 10");
    auto near_zero = cells;
    near_zero[4] = near_zero[5] = 1e-9F;
    check(answer(features, near_zero, columns, std::array<float, 4>{1, 0, 0, 0}).empty());
    auto nonfinite = columns;
    nonfinite[1] = std::numeric_limits<float>::infinity();
    try {
        (void)answer(features, cells, nonfinite, std::array<float, 4>{0, 1, 0, 0});
        throw std::logic_error("nonfinite scores accepted");
    } catch (const std::runtime_error&) {
    }
}

} // namespace

int main() {
    test_token_types();
    test_decode();
    test_invalid_wordpiece_vocabulary();
    test_unicode_wordpiece_and_literal_specials();
    test_duplicate_table_key();
}
