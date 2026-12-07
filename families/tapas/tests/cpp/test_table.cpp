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

void test_numeric_word_unicode_boundaries() {
    const auto encode = [](const std::string&) { return std::vector<std::int32_t>{42}; };
    const auto features =
        prepare("Which code has one?",
                R"({"columns":["Code"],"rows":[["oneé"],["one—way"],["one_way"],["two"]]})",
                {16, 64, 32, 100}, {1, 2, 3}, encode);
    check(features.types[4][4] == 0 && features.types[4][5] == 1);
    check(features.types[4][6] == 1 && features.types[4][7] == 2);
}

void test_numeric_spans_inside_cell_values() {
    const auto encode = [](const std::string&) { return std::vector<std::int32_t>{42}; };
    const auto features = prepare("Which code has 10?",
                                  R"({"columns":["Code"],"rows":[["A10"],["A-20"],["value -30"]]})",
                                  {16, 64, 32, 100}, {1, 2, 3}, encode);
    check(features.types[4][4] == 2 && features.types[4][5] == 3 && features.types[4][6] == 1);
    check(features.types[5][4] == 2 && features.types[5][5] == 1 && features.types[5][6] == 3);
    check(features.types[6][4] == 1 && features.types[6][5] == 2 && features.types[6][6] == 4);
}

nlohmann::json wordpiece_config() {
    using Json = nlohmann::json;
    const std::array<std::string, 6> special{"[PAD]", "[UNK]",  "[CLS]",
                                             "[SEP]", "[MASK]", "[EMPTY]"};
    Json vocab = {{"łodz", 6}, {"plain", 7}};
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
    return {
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
}

void test_invalid_wordpiece_vocabulary() {
    auto config = wordpiece_config();
    constexpr auto unicode = R"({"ranges":[],"mappings":[]})";
    (void)CreateWordPieceTokenizer(config.dump(), 8, unicode);
    config["model"]["vocab"]["plain"] = 6;
    try {
        (void)CreateWordPieceTokenizer(config.dump(), 8, unicode);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("duplicate WordPiece ID accepted");
}

void test_unicode_wordpiece_and_literal_specials() {
    const auto tokenizer = CreateWordPieceTokenizer(
        wordpiece_config().dump(), 8,
        R"({"ranges":[[32,32,1]],"mappings":[[68,"d"],[211,"o"],[321,"ł"],[377,"z"]]})");
    check(tokenizer->encode("ŁÓDŹ [MASK]") == std::vector<std::int32_t>{6, 4});
}

void test_tokenizer_json_schema() {
    auto config = wordpiece_config();
    const std::string unicode = R"({"ranges":[],"mappings":[]})";
    (void)CreateWordPieceTokenizer(config.dump(), 8, unicode);
    const auto rejected = [](const std::string& tokenizer, const std::string& unicode_data) {
        try {
            (void)CreateWordPieceTokenizer(tokenizer, 8, unicode_data);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    check(rejected(config.dump() + '\0' + "x", unicode));
    check(rejected(config.dump(), unicode + '\0' + "x"));
    check(rejected("{\"model\":null," + config.dump().substr(1), unicode));
    check(rejected(config.dump(), R"({"ranges":null,"ranges":[],"mappings":[]})"));
    config["model"]["max_input_chars_per_word"] = 100.0;
    check(rejected(config.dump(), unicode));
}

void test_table_rejects_nul_suffix() {
    const std::string table = R"({"columns":["City"],"rows":[["Paris"]]})";
    const auto encode = [](const std::string&) { return std::vector<std::int32_t>{42}; };
    try {
        (void)prepare("Which city?", table + '\0' + "x", {16, 64, 32, 100}, {1, 2, 3}, encode);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("raw NUL suffix accepted");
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
    test_numeric_word_unicode_boundaries();
    test_numeric_spans_inside_cell_values();
    test_invalid_wordpiece_vocabulary();
    test_unicode_wordpiece_and_literal_specials();
    test_duplicate_table_key();
    test_tokenizer_json_schema();
    test_table_rejects_nul_suffix();
}
