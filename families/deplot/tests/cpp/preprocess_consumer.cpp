/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deplot/runtime/image_preprocess.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

std::vector<char> read(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("deplot cannot open test input");
    return std::vector<char>(std::istreambuf_iterator<char>(input), {});
}

void write(const std::string& path, const std::vector<float>& values) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    if (!output)
        throw std::runtime_error("deplot cannot write preprocessing output");
}

int main(int argc, char** argv) {
    try {
        if (argc != 9)
            throw std::invalid_argument(
                "usage: deplot_preprocess HEADER H W IMAGE H W OUTPUT_PREFIX MAX_PATCHES");
        trtmc::deplot::PreprocessConfig config;
        const auto header = read(argv[1]);
        config.header.assign(header.begin(), header.end());
        config.header_height = std::stoi(argv[2]);
        config.header_width = std::stoi(argv[3]);
        config.max_patches = std::stoi(argv[8]);
        const auto raw = read(argv[4]);
        const auto height = std::stoi(argv[5]), width = std::stoi(argv[6]);
        if (raw.size() != static_cast<std::size_t>(height) * width * 3 * sizeof(float))
            throw std::invalid_argument("deplot test image has invalid dimensions");
        std::vector<float> pixels(raw.size() / sizeof(float));
        std::memcpy(pixels.data(), raw.data(), raw.size());
        const auto result = trtmc::deplot::preprocess(pixels.data(), height, width, config);
        write(std::string(argv[7]) + ".patches", result.patches);
        write(std::string(argv[7]) + ".mask", result.mask);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
