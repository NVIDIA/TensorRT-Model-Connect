/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/perception.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>

namespace {
struct Image {
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> bytes{nullptr, stbi_image_free};
    int width{0}, height{0};

    explicit Image(const char* path) {
        int channels = 0;
        if (!stbi_info(path, &width, &height, &channels) || width < 1 || height < 1 ||
            width > 4096 || height > 4096)
            throw std::invalid_argument("Invalid PNG geometry");
        bytes.reset(stbi_load(path, &width, &height, &channels, 3));
        if (!bytes)
            throw std::invalid_argument("Could not decode PNG");
    }

    trtmc::ImageInput input() const {
        return {{bytes.get(), static_cast<std::size_t>(width) * height * 3},
                static_cast<std::uint32_t>(height),
                static_cast<std::uint32_t>(width)};
    }
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "Expected BUNDLE RUNTIME_DIR FIRST_PNG SECOND_PNG OUTPUT_JSON");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const Image first(argv[3]), second(argv[4]);
        const auto result = trtmc::Model::load(argv[1], options)
                                .task<trtmc::ImagesToKeypointMatches>()
                                .run({first.input(), second.input()});
        const auto view = result.view();
        auto matches = nlohmann::json::array();
        for (std::size_t i = 0; i < view.count; ++i) {
            const auto& match = view.matches[i];
            matches.push_back({match.first.x, match.first.y, match.second.x, match.second.y,
                               match.first_index, match.second_index, match.score});
        }
        std::ofstream output(argv[5]);
        output << nlohmann::json{
            {"first_count", view.first_keypoint_count},
            {"second_count", view.second_keypoint_count},
            {"matches",
             matches}}.dump();
        if (!output)
            throw std::runtime_error("Could not write EfficientLoFTR results");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
