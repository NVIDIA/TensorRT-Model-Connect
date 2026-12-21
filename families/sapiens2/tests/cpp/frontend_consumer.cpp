/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sapiens2/runtime/image_preprocess.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            return 2;
        std::ifstream file(argv[1]);
        const auto c = nlohmann::json::parse(file);
        const int h = c.at("height"), w = c.at("width");
        if (h < 2 || w < 2 || h > 8192 || w > 8192)
            return 2;
        std::vector<float> image(static_cast<std::size_t>(h) * w * 3);
        std::ifstream pixels(c.at("file").get<std::string>(), std::ios::binary);
        pixels.read(reinterpret_cast<char*>(image.data()), image.size() * sizeof(float));
        if (!pixels)
            return 2;
        const auto crop =
            trtmc::sapiens2::crop_geometry(c.at("region").get<std::array<float, 4>>());
        const auto values = trtmc::sapiens2::preprocess_image(
            image.data(), h, w, crop, c.at("mean").get<std::array<float, 3>>(),
            c.at("std").get<std::array<float, 3>>());
        std::ofstream output(argv[2], std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        return output ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
