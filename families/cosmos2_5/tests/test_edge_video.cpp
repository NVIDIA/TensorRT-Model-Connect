/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "edge_video.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main() {
    using trtmc::cosmos2_5::canny_video;
    using trtmc::internal::ImageFormat;
    using trtmc::internal::ImageView;
    constexpr std::size_t side = 16;
    const trtmc::cosmos2_5::Geometry geometry{5, side, side, {}, {}};
    std::array<std::uint8_t, side * side * 3> flat{};
    auto split = flat;
    for (std::size_t y = 0; y < side; ++y) {
        for (std::size_t x = side / 2; x < side; ++x) {
            split[3 * (y * side + x)] = 255;
        }
    }

    const auto frame = [&](const auto& pixels) {
        return ImageView{pixels.data(), pixels.size(), side, side, 3, ImageFormat::UInt8};
    };
    const std::array frames{frame(flat), frame(split), frame(flat), frame(flat), frame(flat)};
    const auto actual = canny_video({{frames.data(), frames.size()}, {}}, geometry);
    const auto area = side * side;
    if (actual.size() != frames.size() * area * 3) {
        throw std::runtime_error("Wrong Canny video tensor size");
    }
    for (std::size_t channel = 0; channel < 3; ++channel) {
        for (std::size_t time = 0; time < frames.size(); ++time) {
            for (std::size_t i = 0; i < area; ++i) {
                const auto index = (channel * frames.size() + time) * area + i;
                const auto expected = time == 1 && i % side == 7 ? 1.0F : -1.0F;
                if (actual.at(index) != expected) {
                    throw std::runtime_error("Wrong Canny edge or CTHW offset");
                }
            }
        }
    }

    auto adapted = geometry;
    adapted.model_height = 32;
    adapted.model_width = 32;
    const auto model_edges = canny_video({{frames.data(), frames.size()}, {}}, adapted);
    if (model_edges.size() != frames.size() * 32 * 32 * 3 || model_edges[0] != -1.0F) {
        throw std::runtime_error("Canny must use model dimensions after validating source frames");
    }
    const trtmc::ImageResult model_output{
        {1.0F, 0.0F, 0.5F, 0.0F, 1.0F, 0.5F, 0.0F, 0.5F, 1.0F, 0.0F, 0.5F, 1.0F}, 1, 2, 3, 2};
    const auto restored = trtmc::cosmos2_5::resize_output_video(model_output, 1, 1);
    if (restored.num_frames != 2 || restored.height != 1 || restored.width != 1 ||
        restored.pixels != std::vector<float>{0.5F, 0.5F, 0.5F, 0.0F, 0.5F, 1.0F}) {
        throw std::runtime_error(
            "Video resize must restore the output size and preserve frame order");
    }

    auto invalid = frames;
    invalid[4].byte_size -= 1;
    try {
        canny_video({{invalid.data(), invalid.size()}, {}}, geometry);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("Edge preprocessor accepted an undersized RGB frame");
}
