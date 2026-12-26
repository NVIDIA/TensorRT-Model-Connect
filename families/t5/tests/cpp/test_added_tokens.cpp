/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    std::ifstream input(argv[1]);
    auto fixture = nlohmann::json::parse(input).at("tokenizer");
    fixture["pre_tokenizer"] = {
        {"type", "Sequence"},
        {"pretokenizers", {{{"type", "WhitespaceSplit"}}, fixture["pre_tokenizer"]}}};
    fixture["added_tokens"] = {
        {{"id", 0}, {"content", "<unk>"}, {"normalized", false}, {"special", true}},
        {{"id", 1}, {"content", "<s>"}, {"normalized", false}, {"special", true}},
        {{"id", 2}, {"content", "</s>"}, {"normalized", false}, {"special", true}},
        {{"id", 12},
         {"content", "<mask>"},
         {"normalized", false},
         {"lstrip", true},
         {"rstrip", true},
         {"special", true}},
        {{"id", 13}, {"content", u8"[\uff21]"}, {"normalized", false}},
        {{"id", 14}, {"content", u8"[\uff22]"}, {"normalized", true}},
        {{"id", 15}, {"content", "<mask>x"}, {"normalized", false}},
    };
    int failures = 0;
    const auto create = [](const nlohmann::json& config, bool special = false) {
        const auto bytes = config.dump();
        return trtmc::CreateUnigramTokenizer(bytes.data(), bytes.size(), special);
    };
    const auto check = [&](const nlohmann::json& config, const std::string& text,
                           const std::vector<int32_t>& expected, bool special = false) {
        const auto actual = create(config, special)->encode(text);
        if (actual != expected) {
            std::cerr << nlohmann::json(text).dump() << ": expected "
                      << nlohmann::json(expected).dump() << ", got "
                      << nlohmann::json(actual).dump() << '\n';
            ++failures;
        }
    };
    check(fixture, "<mask>", {12});
    check(fixture, "A<mask>B", {3, 4, 12, 3, 5});
    check(fixture, "<s>A</s>", {1, 3, 4, 2});
    check(fixture, "<unk><unk>", {0, 0});
    check(fixture, "<mask>x", {15});
    check(fixture, "<mask><mask>", {12, 12});
    check(fixture, u8"[\uff21]", {13});
    check(fixture, "[A]", {3, 0, 4, 0});
    check(fixture, u8"[\uff22]", {14});
    check(fixture, "[B]", {14});
    check(fixture, "A<mask>B", {1, 3, 4, 12, 3, 5, 2}, true);
    auto identity = fixture;
    identity["normalizer"] = nullptr;
    check(identity, u8"A\u0085B", {3, 4, 3, 5});
    check(identity, u8"A\u0085<mask>\u00a0B", {3, 4, 12, 3, 5});
    check(identity, u8"<mask>\u3000<mask>", {12, 12});
    check(identity, "A <mask> B", {3, 4, 12, 3, 5});
    auto spaces = identity;
    spaces["added_tokens"].push_back({{"id", 16}, {"content", " "}, {"normalized", false}});
    check(spaces, "<mask> ", {12, 16});
    check(spaces, "<mask> <mask>", {12, 16, 12});
    spaces["added_tokens"].back()["lstrip"] = true;
    check(spaces, "<mask> ", {12});
    check(spaces, "<mask> B", {12, 3, 5});
    const auto reject = [&](const nlohmann::json& config) {
        try {
            create(config);
            std::cerr << "Accepted unsupported added token\n";
            ++failures;
        } catch (const std::runtime_error&) {
        }
    };
    auto invalid = fixture;
    invalid["added_tokens"][3]["single_word"] = true;
    reject(invalid);
    invalid = fixture;
    invalid["added_tokens"][5]["content"] = u8"\u00ad";
    reject(invalid);
    return failures == 0 ? 0 : 1;
}
