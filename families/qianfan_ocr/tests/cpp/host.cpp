/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qianfan_ocr/runtime/image.h"
#include "families/qianfan_ocr/runtime/prompt.h"
#include "families/qianfan_ocr/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

std::string read(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error(std::string("Cannot read ") + path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

} // namespace

int main(int argc, char** argv) {
    using namespace trtmc::qianfan_ocr;
    using namespace trtmc::internal;
    try {
        if (argc == 1) {
            const ImageConfig config{448, 14, 256, 1, 12};
            check(tile_grid(448, 448, config).tiles() == 1, "square should have one tile");
            check(tile_grid(300, 600, config).tiles() == 3, "wide page should have a thumbnail");
            check(tile_grid(600, 300, config).rows == 2, "tall page should have two tile rows");
            check(tile_grid(1800, 1800, config).tiles() == 10,
                  "large square should use nine cells");
            check(greedy_token({1.0F, 2.0F, 900.0F}, 2) == 1, "padding rows must not be generated");
            const ImagesTextPart image_only[]{ImageView{nullptr, 0, 1, 1, 3, ImageFormat::UInt8}};
            std::vector<ImagesTextMessage> messages(1000, {MessageRole::Assistant, {}});
            messages.back() = {MessageRole::User, {image_only, 1}};
            bool rejected = false;
            try {
                render_prompt({{messages.data(), messages.size()}, {}}, config, 256);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected, "empty message framing must count against the prompt budget");
            std::vector<float> cos, sin;
            text_rotary(3, 2, 8, 10000, cos, sin);
            check(cos.size() == 8 && sin.size() == 8 && cos[0] < -0.98F && sin[4] < -0.75F,
                  "rotary positions differ");
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "tokenize-invalid") {
            const Tokenizer tokenizer(read(argv[2]));
            tokenizer.encode(read(argv[3]), 8192);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "tokenize") {
            const Tokenizer tokenizer(read(argv[2]));
            auto result = nlohmann::json::array();
            for (const auto& text : nlohmann::json::parse(read(argv[3]))) {
                auto ids = tokenizer.encode(text.get<std::string>(), 8192);
                result.push_back({{"text", tokenizer.decode(ids)}, {"ids", std::move(ids)}});
            }
            std::cout << result.dump() << '\n';
            return 0;
        }
        if (argc == 8 && std::string_view(argv[1]) == "prepare") {
            const Tokenizer tokenizer(read(argv[2]));
            const auto pixels = read(argv[3]);
            const auto height = static_cast<std::uint32_t>(std::stoul(argv[4]));
            const auto width = static_cast<std::uint32_t>(std::stoul(argv[5]));
            const auto text = read(argv[6]);
            const ImageConfig config{
                448, 14, 256, 1, 12, {0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F}};
            const ImageView image{pixels.data(),     pixels.size(), height, width, 3,
                                  ImageFormat::UInt8};
            const ImagesTextPart parts[]{image, TextPartView{text}};
            const ImagesTextMessage message{MessageRole::User, {parts, 2}};
            const auto prompt = render_prompt({{&message, 1}, {}}, config, 4096);
            const auto& prepared = prompt.images.at(0);
            const auto patches = preprocess_image(prepared.image, config, prepared.grid);
            std::ofstream output(argv[7], std::ios::binary);
            output.write(reinterpret_cast<const char*>(patches.data()),
                         static_cast<std::streamsize>(sizeof(float) * patches.size()));
            check(static_cast<bool>(output), "Cannot write patches");
            std::cout << nlohmann::json{{"ids", tokenizer.encode(prompt.text, 4096)},
                                        {"tiles", prepared.grid.tiles()}}
                             .dump()
                      << '\n';
            return 0;
        }
        throw std::invalid_argument("Unknown Qianfan-OCR host probe arguments");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
