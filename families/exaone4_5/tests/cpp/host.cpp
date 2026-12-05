/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/exaone4_5/runtime/image.h"
#include "families/exaone4_5/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {
using namespace trtmc::exaone4_5;
using trtmc::internal::ImageFormat;
using trtmc::internal::ImageView;

std::string read(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("could not open test input");
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void check(bool value, const char* description) {
    if (!value)
        throw std::runtime_error(description);
}

void test_image() {
    const ImageConfig config{14, 2, 2, 4, 64, 3136, 802816};
    std::vector<std::uint8_t> input(112 * 140 * 3);
    input[0] = 255;
    const ImageView image{input.data(), input.size(), 112, 140, 3, ImageFormat::UInt8};
    const auto grid = image_grid(image, config);
    check(grid.height == 8 && grid.width == 10, "unexpected image grid");
    const auto output = preprocess_image(image, grid, config);
    check(output.window_ids.size() == 80, "unexpected patch count");
    check(output.window_ids.at(15) == 0 && output.window_ids.at(16) == 1,
          "unexpected boundary between neighboring attention windows");
    check(output.patches.at(0) == output.patches.at(196), "still image frames differ");
    check(output.patches.at(0) != output.patches.at(1), "source pixel order was lost");
    check(output.sin.at(0) == 0 && output.sin.at(32) == 0 && output.sin.at(48) > 0,
          "vision positions must use height and width separately");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            test_image();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "tokenize") {
            Tokenizer tokenizer(read(argv[2]));
            const auto ids = tokenizer.encode(read(argv[3]), 8192);
            std::cout << nlohmann::json({{"ids", ids}, {"decoded", tokenizer.decode(ids)}}).dump()
                      << '\n';
            return 0;
        }
        if (argc == 6 && std::string_view(argv[1]) == "image") {
            const ImageConfig config{14, 2, 2, 4, 64, 3136, 802816};
            const auto bytes = read(argv[2]);
            const auto height = static_cast<std::uint32_t>(std::stoul(argv[3]));
            const auto width = static_cast<std::uint32_t>(std::stoul(argv[4]));
            const ImageView input{bytes.data(), bytes.size(), height, width, 3, ImageFormat::UInt8};
            const auto grid = image_grid(input, config);
            const auto output = preprocess_image(input, grid, config);
            std::ofstream patches(argv[5], std::ios::binary);
            patches.write(reinterpret_cast<const char*>(output.patches.data()),
                          output.patches.size() * sizeof(std::uint16_t));
            if (!patches)
                throw std::runtime_error("could not write test patches");
            std::cout << nlohmann::json({{"grid", {1, grid.height, grid.width}}}).dump() << '\n';
            return 0;
        }
        throw std::invalid_argument(
            "expected tokenize TOKENIZER TEXT or image RGB HEIGHT WIDTH PATCHES");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
