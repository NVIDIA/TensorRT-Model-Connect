/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next/runtime/image_layout.h"
#include "families/llava_next/runtime/tokenizer.h"

#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

int main() {
    using namespace trtmc::llava_next;
    const auto request = nlohmann::json::parse(std::cin);
    std::ifstream tokens(request.at("tokenizer").get<std::string>(), std::ios::binary);
    const std::string tokenizer_bytes((std::istreambuf_iterator<char>(tokens)), {});
    auto tokenizer = make_tokenizer(tokenizer_bytes);
    if (!tokenizer)
        throw std::runtime_error("Expected a BPE tokenizer");
    if (request.contains("texts")) {
        auto encodings = nlohmann::json::array();
        auto decodings = nlohmann::json::array();
        for (const auto& input : request.at("texts")) {
            const auto ids = tokenizer->encode(input.get<std::string>());
            encodings.push_back({{"ids", ids}, {"text", tokenizer->decode(ids)}});
        }
        for (const auto& ids : request.at("decode_ids"))
            decodings.push_back(tokenizer->decode(ids.get<std::vector<int32_t>>()));
        std::cout << nlohmann::json{{"encodings", encodings}, {"decodings", decodings}}.dump()
                  << '\n';
        return 0;
    }
    constexpr std::array<GridSize, 5> grids{
        {{336, 672}, {672, 336}, {672, 672}, {1008, 336}, {336, 1008}}};
    auto layout = image_layout(request.at("height"), request.at("width"), 336, 14,
                               {grids.data(), grids.size()});
    const auto pixel_count =
        static_cast<std::size_t>(layout.original.height) * layout.original.width * 3;
    std::vector<float> rgb(pixel_count);
    std::ifstream pixels(request.at("pixels").get<std::string>(), std::ios::binary);
    if (!pixels.read(reinterpret_cast<char*>(rgb.data()), rgb.size() * sizeof(float)))
        throw std::runtime_error("Cannot read the test image");
    auto tiles = preprocess_image(layout, {rgb.data(), rgb.size()});
    std::ofstream result(request.at("output").get<std::string>(), std::ios::binary);
    for (const auto& tile : tiles)
        result.write(reinterpret_cast<const char*>(tile.data()), tile.size() * sizeof(float));
    if (!result)
        throw std::runtime_error("Cannot write the preprocessed test image");
    std::string formatted = "[INST] ";
    for (std::size_t i = 0; i < layout.feature_count(); ++i)
        formatted += "<image>";
    formatted += "\n" + request.at("question").get<std::string>() + " [/INST]";
    const auto ids = tokenizer->encode(formatted);
    std::cout << nlohmann::json{{"ids", ids},
                                {"tiles", tiles.size()},
                                {"decoded", tokenizer->decode(ids)}}
                     .dump()
              << '\n';
}
