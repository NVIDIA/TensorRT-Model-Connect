/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gte/runtime/tokenizer.h"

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
    const auto& fixture = data.at("tokenizer");
    int failures = 0;
    const auto create = [](const nlohmann::json& config, bool add_special_tokens = false) {
        const auto data = config.dump();
        return trtmc::CreateUnigramTokenizer(data.data(), data.size(), add_special_tokens);
    };
    const auto check = [&](const trtmc::ITokenizer& tokenizer, const std::string& text,
                           const std::vector<int32_t>& expected) {
        if (tokenizer.encode(text) != expected) {
            std::cerr << "Unexpected token IDs for: " << text << '\n';
            ++failures;
        }
    };
    auto tokenizer = create(fixture);
    check(*tokenizer, "AB", {3, 4, 5});
    check(*tokenizer, u8"ＡＢ", {3, 4, 5});
    check(*tokenizer, u8"① ﬁ", {3, 6, 3, 7});
    check(*tokenizer, u8"e\u0301", {3, 8});
    check(*tokenizer, u8"x\u0301", {3, 9});
    check(*tokenizer, u8"x\u0301\u0327", {3, 9});
    check(*tokenizer, u8"A\u200bB", {3, 4, 3, 5});
    check(*tokenizer, u8"A\u00adB", {3, 4, 5});
    check(*tokenizer, u8"éz", {3, 8, 11});
    check(*tokenizer, std::string("A\0B", 3), {3, 4, 0, 5});
    check(*tokenizer, "", {});
    auto framed = create(fixture, true);
    check(*framed, "AB", {1, 3, 4, 5, 2});
    check(*framed, "", {1, 2});
    for (const auto id : {1, 2}) {
        auto missing_frame = fixture;
        missing_frame["model"]["vocab"][id][0] = "unused";
        check(*create(missing_frame), "AB", {3, 4, 5});
        try {
            create(missing_frame, true);
            std::cerr << "Accepted missing Unigram framing token " << id << '\n';
            ++failures;
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("CLS and SEP") == std::string::npos)
                ++failures;
        }
    }

    auto sequence = fixture;
    sequence["normalizer"] = {{"type", "Sequence"}, {"normalizers", {fixture["normalizer"]}}};
    check(*create(sequence), u8"ＡＢ", {3, 4, 5});
    auto identity = fixture;
    identity["normalizer"] = nullptr;
    check(*create(identity), u8"ＡＢ", {3, 0});
    auto identity_tokenizer = create(identity);
    check(*identity_tokenizer, "AB", {3, 4, 5});
    check(*identity_tokenizer, u8"▁A", {3, 4});
    check(*identity_tokenizer, u8"A\u0085B", {3, 4, 0, 5});
    check(*identity_tokenizer, "A  B", {3, 4, 3, 3, 5});
    auto whitespace = identity;
    whitespace["pre_tokenizer"] = {
        {"type", "Sequence"},
        {"pretokenizers", {{{"type", "WhitespaceSplit"}}, identity["pre_tokenizer"]}},
    };
    check(*create(whitespace), u8"A\u0085B", {3, 4, 3, 5});
    auto never = whitespace;
    never["pre_tokenizer"]["pretokenizers"][1]["prepend_scheme"] = "never";
    check(*create(never), "A B", {4, 5});

    const auto check_rejected = [&](const nlohmann::json& config, const char* reason) {
        try {
            create(config);
            std::cerr << "Accepted unsupported configuration: " << reason << '\n';
            ++failures;
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find(reason) == std::string::npos) {
                std::cerr << "Unexpected configuration error: " << error.what() << '\n';
                ++failures;
            }
        }
    };
    auto first = whitespace;
    first["pre_tokenizer"]["pretokenizers"][1]["prepend_scheme"] = "first";
    check_rejected(first, "prepend_scheme: first");
    auto reversed = whitespace;
    reversed["pre_tokenizer"]["pretokenizers"] = {identity["pre_tokenizer"],
                                                  {{"type", "WhitespaceSplit"}}};
    check_rejected(reversed, "WhitespaceSplit before Metaspace");
    auto repeated = whitespace;
    repeated["pre_tokenizer"]["pretokenizers"].push_back(identity["pre_tokenizer"]);
    check_rejected(repeated, "a single Metaspace stage");

    auto added = fixture;
    added["added_tokens"].push_back({{"id", 12},
                                     {"content", "<mask>"},
                                     {"normalized", false},
                                     {"lstrip", true},
                                     {"rstrip", true},
                                     {"special", true}});
    auto added_tokenizer = create(added);
    check(*added_tokenizer, "<mask>", {12});
    check(*added_tokenizer, "A \t<mask> \nB", {3, 4, 12, 3, 5});

    const std::vector<std::string> corrupt_maps = {
        "", "!!!!", "AAAAA", "AAAAAA==", "AAQAAA==", "AAQAAAE=", "AAQAAAA===",
    };
    for (const auto& map : corrupt_maps) {
        auto invalid = fixture;
        invalid["normalizer"]["precompiled_charsmap"] = map;
        try {
            create(invalid);
            std::cerr << "Accepted invalid charsmap: " << map << '\n';
            ++failures;
        } catch (const std::runtime_error&) {
        }
    }
    for (const auto& entry : data.at("invalid_charsmaps").items()) {
        auto invalid = fixture;
        invalid["normalizer"]["precompiled_charsmap"] = entry.value();
        try {
            create(invalid);
            std::cerr << "Accepted corrupt charsmap: " << entry.key() << '\n';
            ++failures;
        } catch (const std::runtime_error&) {
        }
    }
    auto missing = fixture;
    missing["normalizer"].erase("precompiled_charsmap");
    try {
        create(missing);
        std::cerr << "Accepted missing charsmap\n";
        ++failures;
    } catch (const std::runtime_error&) {
    }
    return failures == 0 ? 0 : 1;
}
