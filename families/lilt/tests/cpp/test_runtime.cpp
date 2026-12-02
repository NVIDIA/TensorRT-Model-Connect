/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

int main(int argc, char** argv) try {
    using nlohmann::json;
    if (argc != 3)
        throw std::invalid_argument("Expected a bundle and runtime root");
    json input;
    std::cin >> input;
    const auto image_path = input.at("image").get<std::string>();
    int width = 0, height = 0, channels = 0;
    if (!stbi_info(image_path.c_str(), &width, &height, &channels) || width <= 0 || width > 2048 ||
        height <= 0 || height > 2048)
        throw std::invalid_argument("Invalid LiLT test image");
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(image_path.c_str(), &width, &height, &channels, 3), stbi_image_free);
    if (!pixels)
        throw std::invalid_argument("Could not decode LiLT test image");
    const auto height_u = static_cast<uint32_t>(height), width_u = static_cast<uint32_t>(width);
    trtmc::DocumentWordsToTokenFeaturesRequest request{
        trtmc::ImageInput({pixels.get(), static_cast<size_t>(height_u) * width_u * 3}, height_u,
                          width_u),
        {}};
    for (const auto& word : input.at("words")) {
        const auto& box = word.at("box");
        request.words.push_back({word.at("text"), {box.at(0), box.at(1), box.at(2), box.at(3)}});
    }
    trtmc::LoadOptions options;
    options.runtime_root = argv[2];
    const auto result = trtmc::Model::load(argv[1], options)
                            .task<trtmc::DocumentWordsToTokenFeatures>()
                            .run(request);
    const auto features = result.features();
    std::ofstream output(input.at("output").get<std::string>(), std::ios::binary);
    output.write(reinterpret_cast<const char*>(features.values.data()),
                 static_cast<std::streamsize>(features.values.size() * sizeof(float)));
    output.close();
    if (!output)
        throw std::runtime_error("Could not write LiLT feature output");

    auto tokens = json::array();
    for (const auto& token : result.tokens())
        tokens.push_back({token.token_id, token.word_index, token.token_index});
    std::cout << json{{"rows", features.rows},
                      {"columns", features.columns},
                      {"source_words", result.source_word_count()},
                      {"tokens", tokens}}
                     .dump()
              << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
