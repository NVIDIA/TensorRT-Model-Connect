/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Direct header-only public C++ SDK caller for BridgeTower (all four Tasks).
// Usage: BUNDLE RUNTIME_ROOT IMAGE_F32_BIN HEIGHT WIDTH TEXT
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <trtmc/trtmc.hpp>
#include <vector>

namespace {

std::vector<float> read_float_image(const char* path, std::uint32_t height, std::uint32_t width) {
    const std::size_t expected = static_cast<std::size_t>(height) * width * 3U;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    if (!file || bytes < 0 || static_cast<std::size_t>(bytes) != expected * sizeof(float)) {
        throw std::invalid_argument("float32 RGB image size does not match HEIGHT x WIDTH x 3");
    }
    file.seekg(0);
    std::vector<float> pixels(expected);
    file.read(reinterpret_cast<char*>(pixels.data()), bytes);
    if (!file) {
        throw std::runtime_error("failed to read float32 RGB image");
    }
    return pixels;
}

void write_array(trtmc::Span<const float> values) {
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) {
            std::cout << ',';
        }
        std::cout << values[i];
    }
    std::cout << ']';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT IMAGE_F32_BIN HEIGHT WIDTH TEXT\n";
        return 2;
    }
    try {
        const auto height = static_cast<std::uint32_t>(std::stoul(argv[4]));
        const auto width = static_cast<std::uint32_t>(std::stoul(argv[5]));
        auto pixels = read_float_image(argv[3], height, width);
        const std::string text(argv[6]);

        auto results = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const trtmc::ImageInput img{{pixels.data(), pixels.size()}, height, width};
            auto rel = model.task<trtmc::TextImageToRelevance>().run({text, img});
            auto cross = model.task<trtmc::ImageTextToEmbedding>().run({img, text});
            auto im = model.task<trtmc::ImageToEmbedding>().run({img});
            auto tx =
                model.task<trtmc::TextToEmbedding>().run({text, trtmc::EmbeddingRole::Default});
            return std::tuple{std::move(rel), std::move(cross), std::move(im), std::move(tx)};
        }();
        // Verify results outlive both pixel storage and the loaded Model handle.
        pixels.clear();
        pixels.shrink_to_fit();

        const auto& [rel, cross, im, tx] = results;
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
                  << "{\"relevance_score\":" << rel.score() << ",\"cross_embedding\":";
        write_array(cross.values());
        std::cout << ",\"image_embedding\":";
        write_array(im.values());
        std::cout << ",\"text_embedding\":";
        write_array(tx.values());
        std::cout << "}\n";
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
