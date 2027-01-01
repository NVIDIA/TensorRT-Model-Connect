/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;

void check(const nlohmann::json& fixture, const std::string& text,
           const std::vector<std::int32_t>& expected) {
    const auto data = fixture.dump();
    const auto tokenizer = trtmc::CreateUnigramTokenizer(data.data(), data.size(), false);
    const auto actual = tokenizer->encode(text);
    if (actual != expected) {
        std::cerr << nlohmann::json(text).dump() << ": expected " << nlohmann::json(expected).dump()
                  << ", got " << nlohmann::json(actual).dump() << '\n';
        ++failures;
    }
}

void reject(const nlohmann::json& fixture, const nlohmann::json& pretokenizer) {
    auto invalid = fixture;
    invalid["pre_tokenizer"] = pretokenizer;
    const auto data = invalid.dump();
    try {
        trtmc::CreateUnigramTokenizer(data.data(), data.size(), false);
        std::cerr << "accepted unsupported pre-tokenizer: " << pretokenizer.dump() << '\n';
        ++failures;
    } catch (const std::exception&) {
    }
}
} // namespace

int main() {
    const nlohmann::json metaspace = {{"type", "Metaspace"},
                                      {"replacement", u8"▁"},
                                      {"prepend_scheme", "always"},
                                      {"split", true}};
    nlohmann::json fixture = {{"model",
                               {{"type", "Unigram"},
                                {"unk_id", 0},
                                {"vocab", nlohmann::json::array({{"<unk>", 0.0},
                                                                 {u8"▁", 0.0},
                                                                 {"a", -1.0},
                                                                 {"b", -1.0},
                                                                 {u8"a▁b", 5.0},
                                                                 {"\t", -1.0},
                                                                 {u8"\u00a0", -1.0}})}}},
                              {"pre_tokenizer", metaspace}};
    check(fixture, " ", {1});
    check(fixture, "  ", {1, 1});
    check(fixture, "a ", {1, 2, 1});
    check(fixture, " a", {1, 2});
    check(fixture, "a  b", {1, 2, 1, 1, 3});
    check(fixture, u8"▁a", {1, 2});
    check(fixture, u8"a▁b", {1, 2, 1, 3});
    check(fixture, "a\tb", {1, 2, 5, 3});
    check(fixture, u8"a\u00a0b", {1, 2, 6, 3});
    check(fixture, "", {});
    auto collapsed = fixture;
    collapsed["normalizer"] = {
        {"type", "Replace"}, {"pattern", {{"Regex", " {2,}"}}}, {"content", " "}};
    check(collapsed, "a  b", {1, 2, 1, 3});
    check(collapsed, "  a  b  ", {1, 2, 1, 3, 1});
    check(collapsed, "  ", {1});
    check(collapsed, "a\t\tb", {1, 2, 5, 5, 3});
    auto invalid_normalizer = collapsed;
    invalid_normalizer["normalizer"]["pattern"] = {{"Regex", "\\s+"}};
    try {
        const auto data = invalid_normalizer.dump();
        trtmc::CreateUnigramTokenizer(data.data(), data.size(), false);
        std::cerr << "accepted unsupported Replace normalizer\n";
        ++failures;
    } catch (const std::exception&) {
    }
    fixture["pre_tokenizer"]["split"] = false;
    check(fixture, "a b", {1, 4});
    check(fixture, u8"a▁b", {1, 4});
    fixture["pre_tokenizer"]["prepend_scheme"] = "never";
    fixture["pre_tokenizer"]["add_prefix_space"] = false;
    check(fixture, "a", {2});
    check(fixture, "a b", {4});
    fixture["pre_tokenizer"].erase("prepend_scheme");
    check(fixture, "a", {2});
    fixture["pre_tokenizer"] = metaspace;
    fixture["added_tokens"] = {{{"id", 7}, {"content", "!"}, {"normalized", false}}};
    check(fixture, "a! b", {1, 2, 7, 1, 3});
    fixture.erase("added_tokens");
    fixture["pre_tokenizer"] = {
        {"type", "Sequence"},
        {"pretokenizers", nlohmann::json::array({{{"type", "WhitespaceSplit"}}, metaspace})}};
    check(fixture, "a  b ", {1, 2, 1, 3});
    check(fixture, u8"a\u0085b", {1, 2, 1, 3});
    fixture["pre_tokenizer"]["pretokenizers"][1]["split"] = false;
    check(fixture, "a b", {1, 2, 1, 3});
    fixture["pre_tokenizer"] = nullptr;
    check(fixture, "a b", {2, 0, 3});
    fixture.erase("pre_tokenizer");
    check(fixture, "a", {2});

    reject(fixture, {{"type", "Digits"}, {"individual_digits", true}});
    reject(fixture, {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array()}});
    reject(fixture, {{"type", "Sequence"}});
    reject(fixture, {{"type", "Sequence"}, {"pretokenizers", {{{"type", "WhitespaceSplit"}}}}});
    reject(fixture,
           {{"type", "Sequence"},
            {"pretokenizers", nlohmann::json::array({metaspace, {{"type", "WhitespaceSplit"}}})}});
    reject(fixture, {{"type", "Sequence"},
                     {"pretokenizers", nlohmann::json::array({{{"type", "WhitespaceSplit"}},
                                                              {{"type", "WhitespaceSplit"}},
                                                              metaspace})}});
    reject(fixture, {{"type", "Sequence"},
                     {"pretokenizers", nlohmann::json::array({{{"type", "Digits"}}, metaspace})}});
    auto unsupported = metaspace;
    unsupported["replacement"] = "_";
    reject(fixture, unsupported);
    unsupported = metaspace;
    unsupported["prepend_scheme"] = "first";
    reject(fixture, unsupported);
    unsupported["prepend_scheme"] = "never";
    unsupported["add_prefix_space"] = "false";
    reject(fixture, unsupported);
    unsupported = metaspace;
    unsupported["add_prefix_space"] = false;
    reject(fixture, unsupported);
    return failures == 0 ? 0 : 1;
}
