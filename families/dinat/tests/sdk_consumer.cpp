/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        std::ifstream file(input.at("pixels_file").get<std::string>(), std::ios::binary);
        std::vector<uint8_t> pixels((std::istreambuf_iterator<char>(file)),
                                    std::istreambuf_iterator<char>());
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::ImageToClassScores>();
        std::vector<float> normalized(pixels.size());
        for (size_t i = 0; i < pixels.size(); ++i)
            normalized[i] = pixels[i] / 255.F;
        const trtmc::ImageInput image({normalized.data(), normalized.size()},
                                      input.at("height").get<uint32_t>(),
                                      input.at("width").get<uint32_t>());
        auto result = task.run({image});
        const auto scores = result.scores();
        std::vector<float> values(scores.begin(), scores.end());
        std::ofstream(argv[4]) << nlohmann::json{
            {"scores", values},
            {"kind", result.kind()},
            {"labels", result.labels()},
            {"vocabulary_id",
             result.vocabulary_id()}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
