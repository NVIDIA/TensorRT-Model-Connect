/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_image/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected tokenizer JSON and a list of prompts on stdin");
        std::ifstream tokenizer_file(argv[1]);
        auto tokenizer_description = nlohmann::json::parse(tokenizer_file);
        trtmc::hunyuan_image::Tokenizer tokenizer(tokenizer_description, 152064, 1510);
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
