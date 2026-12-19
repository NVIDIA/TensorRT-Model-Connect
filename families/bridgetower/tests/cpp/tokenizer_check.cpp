/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bridgetower/runtime/tokenizer.h"
#include "trtmc/bundle.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE CASES_JSON\n";
        return 2;
    }
    try {
        const trtmc::BundleReader bundle(argv[1]);
        const auto raw_tok = bundle.read_section("tokenizer.json");
        const trtmc::bridgetower::Tokenizer tokenizer(
            std::string_view(raw_tok.data(), raw_tok.size()));

        std::ifstream in(argv[2]);
        if (!in) {
            throw std::runtime_error("cannot open cases JSON: " + std::string(argv[2]));
        }
        const auto payload = nlohmann::json::parse(in);
        std::size_t checked = 0;
        for (const auto& entry : payload.at("cases")) {
            const auto text = entry.at("text").get<std::string>();
            const auto expected = entry.at("ids").get<std::vector<std::int32_t>>();
            const auto max_len = entry.value("max_tokens", std::size_t{512});
            const auto actual = tokenizer.encode(text, max_len);
            if (actual != expected) {
                std::cerr << "Tokenizer mismatch for text: " << nlohmann::json(text).dump() << "\n"
                          << "  expected: " << nlohmann::json(expected).dump() << "\n"
                          << "  actual:   " << nlohmann::json(actual).dump() << "\n";
                return 1;
            }
            ++checked;
        }
        std::cout << "bridgetower_tokenizer_check PASSED (" << checked << " prompts)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
