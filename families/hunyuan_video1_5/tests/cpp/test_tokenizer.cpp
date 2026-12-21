/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/json_config.h"
#include "families/hunyuan_video1_5/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected tokenizer JSON and a list of prompts on stdin");
        std::ifstream tokenizer_file(argv[1], std::ios::binary);
        if (!tokenizer_file)
            throw std::runtime_error("Failed to open tokenizer JSON");
        const std::vector<char> bytes((std::istreambuf_iterator<char>(tokenizer_file)),
                                      std::istreambuf_iterator<char>());
        const auto tokenizer_description =
            trtmc::hunyuan_video1_5::parse_json_bytes(bytes, argv[1]);
        trtmc::hunyuan_video1_5::Tokenizer tokenizer(tokenizer_description, 152064, 1510);
        const auto input = nlohmann::json::parse(std::cin);
        auto result = nlohmann::json::array();
        for (const auto& entry : input) {
            const auto prompt = entry.get<std::string>();
            const auto text = tokenizer.text(prompt, 1000);
            const auto glyph = tokenizer.glyph(prompt);
            result.push_back({
                {"text_ids", text.ids},
                {"text_mask", text.mask},
                {"glyph_ids", glyph.ids},
                {"glyph_mask", glyph.mask},
            });
        }
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
