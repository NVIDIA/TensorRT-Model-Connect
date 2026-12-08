/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fuyu/runtime/input.h"
#include "families/fuyu/runtime/tokenizer.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

namespace {
void check_rgb_patch() {
    using namespace trtmc;
    const std::array<uint8_t, 6> pixels{0, 127, 255, 255, 127, 0};
    const auto patches = fuyu::patchify(
        {pixels.data(), pixels.size(), 1, 2, 3, internal::ImageFormat::UInt8}, 2, 2, 2);
    if (patches.rows != 1 || patches.columns != 1 || patches.values.size() != 12 ||
        patches.values[0] != -1.0F || patches.values[2] != 1.0F || patches.values[3] != 1.0F ||
        patches.values[5] != -1.0F || std::abs(patches.values[6] + 253.0F / 255.0F) > 1e-7F)
        throw std::runtime_error("Fuyu RGB patch ordering or padding differs");
}
} // namespace

int main(int argc, char** argv) {
    using namespace trtmc;
    using Json = nlohmann::json;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            check_rgb_patch();
            return 0;
        }
        const auto input = Json::parse(std::cin);
        if (argc == 2) {
            std::ifstream file(argv[1]);
            const std::string asset{std::istreambuf_iterator<char>(file),
                                    std::istreambuf_iterator<char>()};
            const fuyu::Tokenizer tokenizer(asset, input.at("vocab"), input.at("eos"));
            Json output = Json::array();
            if (input.contains("grid")) {
                const auto grid = input.at("grid").get<std::array<int, 2>>();
                for (const auto& prompt : input.at("prompts")) {
                    output.push_back(fuyu::prompt_ids(tokenizer, prompt.get<std::string>(),
                                                      {grid[0], grid[1], {}}, input.at("image"),
                                                      input.at("newline"), input.at("bos"),
                                                      input.at("answer"), input.at("budget")));
                }
            } else {
                for (const auto& prompt : input.at("prompts")) {
                    const auto ids =
                        tokenizer.encode(prompt.get<std::string>(), input.at("budget"));
                    output.push_back({{"ids", ids}, {"text", tokenizer.decode(ids)}});
                }
            }
            std::cout << output.dump() << '\n';
        } else {
            const auto pixels = input.at("pixels").get<std::vector<uint8_t>>();
            const auto patches = fuyu::patchify(
                {pixels.data(), pixels.size(), input.at("height"), input.at("width"), 3,
                 internal::ImageFormat::UInt8},
                input.at("target_height"), input.at("target_width"), input.at("patch"));
            std::cout << Json{{"rows", patches.rows},
                              {"columns", patches.columns},
                              {"values", patches.values}}
                             .dump()
                      << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
