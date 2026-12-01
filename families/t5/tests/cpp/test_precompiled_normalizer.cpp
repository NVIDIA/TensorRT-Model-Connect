/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5/runtime/tokenizer.h"

#include <algorithm>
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
    const auto data = nlohmann::json::parse(input);
    const auto fixture = data.at("tokenizer");
    int failures = 0;
    const auto create = [](const nlohmann::json& config) {
        const auto bytes = config.dump();
        return trtmc::CreateUnigramTokenizer(bytes.data(), bytes.size(), false);
    };
    const auto check = [&](const nlohmann::json& config, const std::string& text,
                           const std::vector<int32_t>& expected) {
        const auto actual = create(config)->encode(text);
        if (actual != expected) {
            std::cerr << nlohmann::json(text).dump() << ": expected "
                      << nlohmann::json(expected).dump() << ", got "
                      << nlohmann::json(actual).dump() << '\n';
            ++failures;
        }
    };
    check(fixture, "AB", {3, 4, 5});
    check(fixture, u8"\uff21\uff22", {3, 4, 5});
    check(fixture, u8"\u2460 \ufb01", {3, 6, 3, 7});
    check(fixture, u8"e\u0301", {3, 8});
    check(fixture, u8"x\u0301", {3, 9});
    check(fixture, u8"x\u0301\u0327", {3, 9});
    check(fixture, u8"A\u200bB", {3, 4, 3, 5});
    check(fixture, u8"A\u00adB", {3, 4, 5});
    check(fixture, std::string("A\0B", 3), {3, 4, 0, 5});
    check(fixture, "", {});
    auto collapsed = fixture;
    collapsed["normalizer"] = {
        {"type", "Sequence"},
        {"normalizers",
         nlohmann::json::array(
             {fixture["normalizer"],
              {{"type", "Replace"}, {"pattern", {{"Regex", " {2,}"}}}, {"content", " "}}})}};
    check(collapsed, u8"Ａ\u200b\u200bＢ", {3, 4, 3, 5});
    std::reverse(collapsed["normalizer"]["normalizers"].begin(),
                 collapsed["normalizer"]["normalizers"].end());
    check(collapsed, u8"Ａ\u200b\u200bＢ", {3, 4, 3, 3, 5});
    auto map_b = fixture["normalizer"];
    map_b["precompiled_charsmap"] = data.at("normalizer_maps").at("B_to_A");
    auto sequence = fixture;
    sequence["normalizer"] = {{"type", "Sequence"},
                              {"normalizers", {fixture["normalizer"], map_b}}};
    check(sequence, u8"\uff21\uff22", {3, 4, 4});
    sequence["normalizer"]["normalizers"] = {map_b, fixture["normalizer"]};
    check(sequence, u8"\uff21\uff22", {3, 4, 5});
    auto map_a = fixture["normalizer"];
    map_a["precompiled_charsmap"] = data.at("normalizer_maps").at("a_to_A");
    sequence["normalizer"]["normalizers"] = {{{"type", "Lowercase"}}, map_a};
    check(sequence, "A", {3, 4});
    sequence["normalizer"]["normalizers"] = {map_a, {{"type", "Lowercase"}}};
    check(sequence, "A", {3, 0});
    auto suffix = fixture;
    suffix["normalizer"]["precompiled_charsmap"] = data.at("valid_charsmaps").at("ascii_suffix");
    check(suffix, u8"\ufb01", {3, 0});
    suffix["normalizer"]["precompiled_charsmap"] = data.at("valid_charsmaps").at("empty_suffix");
    check(suffix, u8"\ufb01", {});
    suffix["normalizer"]["precompiled_charsmap"] = data.at("valid_charsmaps").at("unicode_pool");
    check(suffix, "AB", {3, 4, 5});
    auto identity = fixture;
    identity["normalizer"] = nullptr;
    check(identity, u8"\uff21\uff22", {3, 0});
    identity.erase("normalizer");
    check(identity, "AB", {3, 4, 5});
    const auto reject = [&](const nlohmann::json& config) {
        try {
            create(config);
            std::cerr << "Accepted invalid Precompiled map\n";
            ++failures;
        } catch (const std::runtime_error&) {
        }
    };
    for (const auto& entry : data.at("invalid_charsmaps").items()) {
        auto invalid = fixture;
        invalid["normalizer"]["precompiled_charsmap"] = entry.value();
        reject(invalid);
    }
    for (const auto& map : {"", "!!!!", "AAAAA", "AAAAAA==", "AAQAAA==", "AAQAAAE="}) {
        auto invalid = fixture;
        invalid["normalizer"]["precompiled_charsmap"] = map;
        reject(invalid);
    }
    auto missing = fixture;
    missing["normalizer"].erase("precompiled_charsmap");
    reject(missing);
    missing["normalizer"]["precompiled_charsmap"] = 7;
    reject(missing);
    auto normalized_unknown = fixture;
    normalized_unknown["model"]["unk_id"] = 4;
    normalized_unknown["model"]["vocab"].push_back({"AA", -3.0});
    check(normalized_unknown, u8"ＡＡ", {3, 12});
    check(normalized_unknown, u8"Ａ?", {3, 4});
    return failures == 0 ? 0 : 1;
}
