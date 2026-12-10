/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vaultgemma/runtime/generation_config.h"
#include "families/vaultgemma/runtime/profile_health.h"
#include "families/vaultgemma/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check_generation_defaults() {
    for (const auto capacity : {2, 32, 33, 1024}) {
        const auto fields = trtmc::vaultgemma::generation_fields(capacity);
        const trtmc::Span<const trtmc::internal::ConfigField> view{fields.data(), fields.size()};
        const auto count = trtmc::internal::config_get<std::int64_t>({}, view, "max_new_tokens");
        const auto expected = capacity <= 32 ? capacity - 1 : 32;
        check(count == expected, "Default generation count must fit after BOS");
    }
}

void self_test() {
    check_generation_defaults();
    using Json = nlohmann::json;
    using Tokenizer = trtmc::vaultgemma::Tokenizer;
    auto pieces = Json::array({"<pad>", "<eos>", "<bos>", "a", "b", "ab", "▁", "▁ab", "<tag>"});
    const std::string_view hex = "0123456789ABCDEF";
    for (unsigned int value = 0; value < 256; ++value)
        pieces.push_back(std::string{'<', '0', 'x', hex[value >> 4], hex[value & 15], '>'});
    const Json data{{"pieces", pieces},
                    {"merges", {{3, 4, 5}, {6, 5, 7}}},
                    {"added", {{0, true}, {1, true}, {2, true}, {8, false}}}};
    std::string with_nul = data.dump();
    with_nul.push_back(char{0});
    with_nul.append("trailing data");
    bool rejected_nul = false;
    try {
        Tokenizer malformed(with_nul, static_cast<Tokenizer::Id>(pieces.size()), 2);
    } catch (const std::invalid_argument&) {
        rejected_nul = true;
    }
    check(rejected_nul, "VaultGemma must reject JSON masked by an embedded NUL");

    const Tokenizer tokenizer(data.dump(), static_cast<Tokenizer::Id>(pieces.size()), 2);
    check(tokenizer.encode(" ab<tag>ab", 4) == std::vector<Tokenizer::Id>{2, 7, 8, 5},
          "VaultGemma must merge normalized spaces and preserve added tokens");
    check(tokenizer.encode("", 1) == std::vector<Tokenizer::Id>{2},
          "VaultGemma must include BOS for empty text prefixes");
    check(tokenizer.decode({2, 7, 8, 5, 1}) == " ab<tag>ab",
          "VaultGemma must preserve spaces and omit special tokens");
    check(tokenizer.decode({9 + 0xf0, 9 + 0x9f, 9 + 0x8d, 9 + 0x84}) == "🍄",
          "VaultGemma must join valid fallback bytes");
    check(tokenizer.decode({9 + 0x41, 9 + 0xff, 9 + 0x42}) == "���",
          "VaultGemma must replace an invalid fallback group");
    bool exceeded = false;
    try {
        tokenizer.encode(" ab<tag>ab", 3);
    } catch (const std::invalid_argument&) {
        exceeded = true;
    }
    check(exceeded, "VaultGemma must reject an over-budget token sequence");

    constexpr std::string_view malformed_utf8[] = {
        "\xff", "\xe2\x96", "\xc0\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "<tag>\xff",
    };
    for (const auto text : malformed_utf8) {
        bool malformed = false;
        try {
            tokenizer.encode(text, 16);
        } catch (const std::invalid_argument&) {
            malformed = true;
        }
        check(malformed, "VaultGemma must reject malformed UTF-8 after any token boundary");
    }

    // Replacing an ASCII space precedes fallback even if the marker has no piece.
    pieces[6] = "c";
    auto fallback_data = data;
    fallback_data["pieces"] = pieces;
    fallback_data["merges"] = {{3, 4, 5}};
    const Tokenizer fallback(fallback_data.dump(), static_cast<Tokenizer::Id>(pieces.size()), 2);
    check(fallback.encode(" ", 4) == std::vector<Tokenizer::Id>{2, 9 + 0xe2, 9 + 0x96, 9 + 0x81},
          "VaultGemma must fall back on normalized space bytes");

    struct Profile {
        bool usable;
        bool ok() const { return usable; }
    };
    using trtmc::vaultgemma::require_healthy_profiles;
    require_healthy_profiles(Profile{true}, Profile{true});
    for (const bool prefill_ok : {false, true}) {
        bool rejected_failed_stream = false;
        try {
            require_healthy_profiles(Profile{prefill_ok}, Profile{!prefill_ok});
        } catch (const std::runtime_error&) {
            rejected_failed_stream = true;
        }
        check(rejected_failed_stream, "Either failed profile must block the next request");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc != 4)
            return 2;
        std::ifstream input(argv[1], std::ios::binary);
        if (!input)
            throw std::runtime_error("Could not open tokenizer data");
        const std::string serialized(std::istreambuf_iterator<char>{input}, {});
        const trtmc::vaultgemma::Tokenizer tokenizer(serialized, std::stoi(argv[2]),
                                                     std::stoi(argv[3]));
        const auto requests = nlohmann::json::parse(std::cin);
        auto results = nlohmann::json::array();
        for (const auto& prompt : requests) {
            if (prompt.is_array()) {
                results.push_back({
                    {"text", tokenizer.decode(prompt.get<std::vector<std::int32_t>>())},
                });
            } else {
                const auto ids = tokenizer.encode(prompt.get<std::string>(), 1024);
                results.push_back({{"ids", ids}, {"text", tokenizer.decode(ids)}});
            }
        }
        std::cout << results.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
