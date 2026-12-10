/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/jetmoe/runtime/json.h"
#include "families/jetmoe/runtime/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_json_contract() {
    const std::string escaped = R"({"value":"\u0000"})";
    if (trtmc::jetmoe::parse_no_duplicates(escaped).at("value") != std::string(1, '\0'))
        throw std::runtime_error("JSON parser did not preserve escaped NUL");
    try {
        trtmc::jetmoe::parse_no_duplicates(escaped + '\0' + "{}");
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("JSON parser accepted a raw NUL and trailing bytes");
}

void check_byte_fallback_spellings() {
    nlohmann::json vocab{{"<unk>", 0}, {"<s>", 1}, {"</s>", 2}, {"▁", 3}};
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (int i = 0; i < 256; ++i) {
        const std::string key{'<', '0', 'x', hex[i / 16], hex[i % 16], '>'};
        vocab[key] = i + 4;
    }
    vocab["<0xc3>"] = 260;
    vocab["<0xa9>"] = 261;
    vocab["<0x+f>"] = 262;
    const nlohmann::json state{{"model", {{"vocab", vocab}, {"merges", nlohmann::json::array()}}}};
    const trtmc::jetmoe::Tokenizer tokenizer(state.dump(), 263);
    if (tokenizer.decode({260, 261, 262}) != "é\x0f")
        throw std::runtime_error("ByteFallback did not decode alternative hexadecimal spellings");
}

} // namespace

int main(int argc, char** argv) {
    check_json_contract();
    check_byte_fallback_spellings();
    if (argc != 2)
        throw std::invalid_argument("Usage: tokenizer_check TOKENIZER_JSON");
    std::ifstream file(argv[1]);
    if (!file)
        throw std::runtime_error("Could not open the tokenizer");
    const std::string state{std::istreambuf_iterator<char>(file), {}};
    const trtmc::jetmoe::Tokenizer tokenizer(state, 32000);
    const auto request = nlohmann::json::parse(std::cin);
    nlohmann::json result = nlohmann::json::array();
    for (const auto& item : request) {
        if (item.is_string())
            result.push_back(tokenizer.encode(item.get<std::string>(), 4096));
        else if (item.is_array())
            result.push_back(tokenizer.decode(item.get<std::vector<std::int32_t>>()));
        else {
            const auto invalid_utf8 = item.at("invalid_utf8").get<bool>();
            const auto text = invalid_utf8 ? std::string("\xC0\x80") : std::string("abc");
            const std::size_t budget = invalid_utf8 ? 4096 : 1;
            try {
                static_cast<void>(tokenizer.encode(text, budget));
                throw std::runtime_error("Encoder accepted an invalid request");
            } catch (const std::invalid_argument& error) {
                result.push_back(error.what());
            }
        }
    }
    std::cout << result.dump() << '\n';
}
