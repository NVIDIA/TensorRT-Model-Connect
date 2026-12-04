/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for I-JEPA end-to-end validation. */
#include "trtmc/features.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* raw) {
    std::size_t pos = 0;
    const unsigned long long val = std::stoull(raw, &pos, 10);
    if (pos == 0 || raw[pos] != '\0' || val == 0 ||
        val > static_cast<unsigned long long>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("invalid image dimension");
    }
    return static_cast<std::uint32_t>(val);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH OUT_TOKENS_F32\n";
        return 2;
    }
    try {
        const std::uint32_t height = parse_dim(argv[4]);
        const std::uint32_t width = parse_dim(argv[5]);
        if (static_cast<std::size_t>(height) >
            std::numeric_limits<std::size_t>::max() / width / 3 / sizeof(float)) {
            throw std::invalid_argument("overflowing image dimensions");
        }
        const std::size_t count = static_cast<std::size_t>(height) * width * 3U;
        std::vector<float> pixels(count);
        std::ifstream file(argv[3], std::ios::binary);
        file.read(reinterpret_cast<char*>(pixels.data()),
                  static_cast<std::streamsize>(count * sizeof(float)));
        if (!file || file.peek() != EOF)
            throw std::runtime_error("RGB float32 file size mismatch");

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);

        const trtmc::ImageInput image{{pixels.data(), pixels.size()}, height, width};
        const auto joint = model.task<trtmc::ImageToTokenAndPooledFeatures>().run({image});
        const auto tokens = model.task<trtmc::ImageToTokenFeatures>().run({image});
        const auto pooled = model.task<trtmc::ImageToPooledFeatures>().run({image});

        const auto expected_elements =
            static_cast<std::size_t>(joint.features().rows) * joint.features().columns;
        if (joint.features().rows != tokens.features().rows ||
            joint.features().columns != tokens.features().columns ||
            joint.features().values.size() != expected_elements ||
            tokens.features().values.size() != expected_elements ||
            joint.tokens().size() != joint.features().rows ||
            tokens.tokens().size() != tokens.features().rows ||
            joint.grid_rows() != tokens.grid_rows() ||
            joint.grid_columns() != tokens.grid_columns() ||
            joint.pooled_values().size() != joint.features().columns ||
            pooled.values().size() != joint.features().columns || joint.pooling() != "mean" ||
            joint.normalization() != "none" || pooled.pooling() != "mean" ||
            pooled.normalization() != "none") {
            throw std::runtime_error("I-JEPA C++ task outputs disagree in shape or metadata");
        }

        for (std::size_t i = 0; i < joint.features().values.size(); ++i) {
            const float v = joint.features().values[i];
            if (!std::isfinite(v) || v != tokens.features().values[i])
                throw std::runtime_error("I-JEPA C++ token features disagree or are non-finite");
        }
        for (std::size_t i = 0; i < joint.tokens().size(); ++i) {
            const auto a = joint.tokens()[i];
            const auto b = tokens.tokens()[i];
            if (a.role != b.role || a.grid_row != b.grid_row || a.grid_column != b.grid_column ||
                a.x_min != b.x_min || a.y_min != b.y_min || a.x_max != b.x_max ||
                a.y_max != b.y_max) {
                throw std::runtime_error("I-JEPA C++ token metadata disagree");
            }
        }
        for (std::size_t i = 0; i < joint.pooled_values().size(); ++i) {
            const float v = joint.pooled_values()[i];
            if (!std::isfinite(v) || v != pooled.values()[i])
                throw std::runtime_error("I-JEPA C++ pooled features disagree or are non-finite");
        }

        std::ofstream out_tokens(argv[6], std::ios::binary);
        out_tokens.write(
            reinterpret_cast<const char*>(joint.features().values.data()),
            static_cast<std::streamsize>(joint.features().values.size() * sizeof(float)));
        if (!out_tokens)
            throw std::runtime_error("failed to write I-JEPA C++ token matrix");

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        std::cout << "{\"rows\":" << joint.features().rows
                  << ",\"columns\":" << joint.features().columns
                  << ",\"grid_rows\":" << joint.grid_rows()
                  << ",\"grid_columns\":" << joint.grid_columns() << ",\"pooling\":\""
                  << joint.pooling() << "\",\"normalization\":\"" << joint.normalization()
                  << "\",\"tokens\":[";
        for (std::size_t i = 0; i < joint.tokens().size(); ++i) {
            const auto t = joint.tokens()[i];
            if (i != 0)
                std::cout << ',';
            std::cout << "{\"role\":" << t.role << ",\"grid_row\":" << t.grid_row
                      << ",\"grid_column\":" << t.grid_column << ",\"box\":[" << t.x_min << ','
                      << t.y_min << ',' << t.x_max << ',' << t.y_max << "]}";
        }
        std::cout << "],\"pooled\":[";
        for (std::size_t i = 0; i < joint.pooled_values().size(); ++i) {
            if (i != 0)
                std::cout << ',';
            std::cout << joint.pooled_values()[i];
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
