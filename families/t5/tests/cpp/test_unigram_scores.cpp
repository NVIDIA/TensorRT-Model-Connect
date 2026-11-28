/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {
int failures = 0;

void check(const nlohmann::json& fixture, const std::string& text,
           const std::vector<std::int32_t>& expected) {
    const std::string data = fixture.dump();
    const auto tokenizer = trtmc::CreateUnigramTokenizer(data.data(), data.size(), false);
    const auto actual = tokenizer->encode(text);
    if (actual != expected) {
        std::cerr << text << ": expected " << nlohmann::json(expected).dump() << ", got "
                  << nlohmann::json(actual).dump() << '\n';
        ++failures;
    }
}
} // namespace

int main() {
    nlohmann::json fixture = {
        {"model",
         {{"type", "Unigram"},
          {"unk_id", 0},
          {"vocab", nlohmann::json::array(
                        {{"<unk>", 0.0}, {u8"\u2581", 0.0}, {"a", -0.1}, {"aa", -0.200000001}})}}},
        {"pre_tokenizer", {{"type", "Metaspace"}, {"add_prefix_space", true}}},
    };
    check(fixture, "aa", {1, 2, 2});
    check(fixture, "a?", {1, 2, 0});
    fixture["model"]["vocab"][3][1] = -0.2;
    check(fixture, "aa", {1, 3});
    fixture["model"]["vocab"] = nlohmann::json::array({
        {"<unk>", 0.0},
        {u8"\u2581", -2.0122928619384766},
        {"l", -6.139498710632324},
        {"ll", -7.887749195098877},
    });
    check(fixture, "lll", {1, 2, 3});
    check(fixture, "ll", {1, 3});
    check(fixture, "", {});
    return failures == 0 ? 0 : 1;
}
