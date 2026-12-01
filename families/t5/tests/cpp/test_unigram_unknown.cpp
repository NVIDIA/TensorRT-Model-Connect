/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

int main() {
    const nlohmann::json fixture = {
        {"model",
         {{"type", "Unigram"},
          {"unk_id", 0},
          {"vocab",
           nlohmann::json::array({{"<unk>", 0.0}, {u8"\u2581", 0.0}, {"a", -1.0}, {"b", -2.0}})}}},
        {"pre_tokenizer", {{"type", "Metaspace"}, {"add_prefix_space", true}}},
    };
    const std::vector<std::pair<std::string, std::vector<std::int32_t>>> cases = {
        {"??", {1, 0}},
        {u8"\u65e5\u672c\u8a9e", {1, 0}},
        {u8"\U0001f600\U0001f601", {1, 0}},
        {"?a??b?", {1, 0, 2, 0, 3, 0}},
        {"a??a", {1, 2, 0, 2}},
        {"? ?", {1, 0, 1, 0}},
        {"aaa", {1, 2, 2, 2}},
        {"<unk><unk>", {1, 0}},
        {"?<unk>?", {1, 0}},
        {"", {}},
    };
    int failures = 0;
    const auto check = [&](const nlohmann::json& config, const std::string& text,
                           const std::vector<std::int32_t>& expected) {
        const auto data = config.dump();
        const auto tokenizer = trtmc::CreateUnigramTokenizer(data.data(), data.size(), false);
        const auto actual = tokenizer->encode(text);
        if (actual != expected) {
            std::cerr << text << ": expected " << nlohmann::json(expected).dump() << ", got "
                      << nlohmann::json(actual).dump() << '\n';
            ++failures;
        }
    };
    for (const auto& [text, expected] : cases)
        check(fixture, text, expected);
    auto literal_unknown = fixture;
    literal_unknown["model"]["vocab"] =
        nlohmann::json::array({{"x", 0.0}, {u8"▁", 0.0}, {"xx", -1.0}, {"a", -1.0}});
    check(literal_unknown, "xx", {1, 2});
    check(literal_unknown, "xxx", {1, 0});
    check(literal_unknown, "x?x", {1, 0});
    check(literal_unknown, "xax", {1, 0, 3, 0});
    literal_unknown["model"]["vocab"][0][0] = u8"é";
    literal_unknown["model"]["vocab"][2][0] = u8"éé";
    check(literal_unknown, u8"éé", {1, 2});
    check(literal_unknown, u8"é?é", {1, 0});
    auto extracted = fixture;
    extracted["added_tokens"] = {
        {{"id", 0}, {"content", "<unk>"}, {"normalized", false}, {"special", true}}};
    check(extracted, "<unk><unk>", {0, 0});
    return failures == 0 ? 0 : 1;
}
