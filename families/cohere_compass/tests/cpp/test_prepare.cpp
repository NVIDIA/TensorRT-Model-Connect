/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "engine_contract.h"
#include "prepare.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

using namespace trtmc::cohere_compass;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

int main() {
    const Binding patches{"patches", trtmc::DType::kFloat32, {4, 1536}, {4096, 1536}};
    require_binding(patches, trtmc::DType::kFloat32, patches.minimum, patches.maximum);
    bool rejected = false;
    try {
        require_binding(patches, trtmc::DType::kFloat32, patches.minimum, {4096, 512});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "mismatched binding dimension must fail before inference");
    rejected = false;
    try {
        require_binding(patches, trtmc::DType::kBFloat16, patches.minimum, patches.maximum);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "mismatched binding dtype must fail before inference");

    using trtmc::internal::ImageFormat;
    using trtmc::internal::ImageView;
    const std::uint8_t pixels[]{255, 0, 10, 0, 255, 20, 30, 0, 255, 40, 50, 60};
    const VisionConfig config{1, 2, 2, 4, 4, 4, 4, 4};
    const auto image =
        prepare_image(ImageView{pixels, sizeof(pixels), 2, 2, 3, ImageFormat::UInt8}, config);
    require(image.grid_h == 2 && image.grid_w == 2, "incorrect patch grid");
    require(image.patches.size() == 24, "incorrect temporal patch replication");
    require(image.patches[0] == 1 && image.patches[1] == 1 && image.patches[2] == -1 &&
                image.patches[3] == -1 && image.patches[6] == -1 && image.patches[8] == 1,
            "incorrect RGB channel or temporal order");
    require(image.position_indices[0] == 0 && image.position_indices[12] == 15,
            "position-grid interpolation must align endpoints");
    require(image.sines[4] == 0 && std::abs(image.sines[5] - std::sin(1.0F)) < 1e-6F &&
                std::abs(image.sines[8] - std::sin(1.0F)) < 1e-6F && image.sines[9] == 0,
            "vision rotary positions must use both spatial axes");

    constexpr std::uint8_t source[]{0, 10, 200, 250, 5, 55, 100, 200, 0, 250, 240, 20, 10, 250, 31};
    constexpr std::uint8_t reference[]{0,   77,  26,  136, 255, 47,  134, 148,
                                       115, 100, 206, 0,   96,  162, 169, 79};
    std::vector<std::uint8_t> source_rgb;
    for (auto pixel : source)
        source_rgb.insert(source_rgb.end(), {pixel, pixel, pixel});
    const auto resized =
        prepare_image(ImageView{source_rgb.data(), source_rgb.size(), 3, 5, 3, ImageFormat::UInt8},
                      VisionConfig{1, 2, 2, 4, 4, 4, 32, 16});
    require(resized.grid_h == 4 && resized.grid_w == 4, "resize must round ties to even");
    for (std::size_t i = 0; i < std::size(reference); ++i) {
        const auto pixel = std::lround((resized.patches[i * 6] + 1) * 127.5F);
        require(pixel == reference[i], "bicubic resize must match the antialiased reference");
    }

    const auto positions = text_positions(3, 2, 4, 2);
    require(positions.size() == 13 && positions[3] == Position{3, 3, 3} &&
                positions[10] == Position{3, 4, 6} && positions[11] == Position{7, 7, 7},
            "text positions must advance by the larger image dimension after image tokens");
    const auto sliding = attention_mask(4, 2);
    const auto excluded = -std::numeric_limits<float>::infinity();
    require(sliding[0] == 0 && sliding[1] == excluded && sliding[12] == excluded &&
                sliding[13] == excluded && sliding[14] == 0 && sliding[15] == 0,
            "sliding window must exclude older and future tokens");
}
