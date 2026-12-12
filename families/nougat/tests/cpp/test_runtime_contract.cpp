/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nougat/runtime/bundle_json.h"
#include "families/nougat/runtime/image_preprocess.h"
#include "families/nougat/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

int main() {
    using namespace trtmc::nougat;
    using trtmc::internal::ImageFormat;
    using trtmc::internal::ImageView;
    // The 2x3 gray rectangle lies at a corner of the original image. Cropping
    // and preserving its aspect ratio must instead center a 4x6 rectangle.
    std::array<std::uint8_t, 24> page{};
    page.fill(255);
    for (std::size_t y = 1; y < 3; ++y)
        std::fill_n(page.data() + y * 6 + 3, 3, 40);
    PreprocessConfig config;
    config.height = 8;
    config.width = 6;
    auto pixels =
        preprocess(ImageView{page.data(), page.size(), 4, 6, 1, ImageFormat::UInt8}, config);
    if (pixels.size() != 144)
        throw std::runtime_error("Nougat did not produce a CHW page");
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto dark = -config.image_mean[channel] / config.image_std[channel];
        const auto gray =
            (static_cast<float>(40 * config.rescale_factor) - config.image_mean[channel]) /
            config.image_std[channel];
        for (std::size_t index = 0; index < 48; ++index) {
            const auto row = index / 6;
            const auto expected = row >= 2 && row < 6 ? gray : dark;
            if (std::abs(pixels[channel * 48 + index] - expected) > 1e-6F)
                throw std::runtime_error("Nougat did not center the cropped RGB content");
        }
    }

    // Pillow RGB reduce((3, 1)) of the levels 255, 255, 254 yields 254.
    // Exact round-half-up integer division instead yields 255.
    if (reduce_channel(764, 3) != 254 || reduce_channel(508, 2) != 254)
        throw std::runtime_error("Nougat thumbnail reduction disagrees with Pillow");

    constexpr std::string_view duplicate = R"({"outer":[{"id":2,"id":3}]})";
    bool refused_duplicate = false;
    try {
        (void)parse_bundle_json({duplicate.begin(), duplicate.end()});
    } catch (const std::runtime_error& error) {
        refused_duplicate =
            std::string_view(error.what()).find("duplicate key") != std::string_view::npos;
    }
    if (!refused_duplicate)
        throw std::runtime_error("Nougat accepted duplicate section JSON keys");

    // RGB float inputs follow the reference's uint8 conversion. Half-scale
    // is level 127, not 128, even on an otherwise uniform page.
    const std::array<float, 3> fractional{0.5F, 0.5F, 0.5F};
    const ImageView float_view{fractional.data(),   sizeof(fractional), 1, 1, 3,
                               ImageFormat::Float32};
    const auto level_127 =
        (static_cast<float>(127 * config.rescale_factor) - config.image_mean[0]) /
        config.image_std[0];
    const auto half_pixels = preprocess(float_view, config);
    if (half_pixels.at(3 * config.width + 3) != level_127)
        throw std::runtime_error("Nougat rounded normalized input instead of truncating it");

    const auto reject_nonfinite = [&](const PreprocessConfig& defective) {
        bool rejected = false;
        try {
            (void)preprocess(float_view, defective);
        } catch (const std::invalid_argument& error) {
            rejected = std::string_view(error.what()).find("finite channel normalization") !=
                       std::string_view::npos;
        }
        if (!rejected)
            throw std::runtime_error("Nougat accepted non-finite normalized pixels");
    };
    auto defective = config;
    defective.image_std[0] = 1e-40F;
    reject_nonfinite(defective);
    defective = config;
    defective.rescale_factor = 1e38;
    reject_nonfinite(defective);

    const auto check_resize_refused = [](std::uint32_t height, std::uint32_t width) {
        const std::vector<std::uint8_t> image(static_cast<std::size_t>(height) * width);
        try {
            (void)preprocess(
                ImageView{image.data(), image.size(), height, width, 1, ImageFormat::UInt8},
                PreprocessConfig{});
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find("resize work limit") != std::string_view::npos)
                return;
            throw;
        }
        throw std::runtime_error("Nougat accepted excessive intermediate resize work");
    };
    // The small strip exceeds the first resize output limit. Each large page
    // fits that limit at 8,400 x 672, but its first pass needs 8,400 x 1,600.
    check_resize_refused(65, 1);
    check_resize_refused(20000, 1600);
    check_resize_refused(1600, 20000);

    const std::array<std::uint8_t, 18> strip{};
    const PreprocessConfig scan;
    if (preprocess(ImageView{strip.data(), strip.size(), 18, 1, 1, ImageFormat::UInt8}, scan)
            .size() != static_cast<std::size_t>(3) * scan.height * scan.width)
        throw std::runtime_error("Nougat rejected a strip within the resize work limit");

    // The same off-corner content must crop identically across RGB8 and
    // Float32 RGBA. Alpha is ignored and the three RGB levels are distinct.
    std::array<std::uint8_t, 4 * 6 * 3> colored_page{};
    colored_page.fill(255);
    for (std::size_t y = 1; y < 3; ++y) {
        for (std::size_t x = 3; x < 6; ++x) {
            const auto index = (y * 6 + x) * 3;
            colored_page[index] = 20;
            colored_page[index + 1] = 80;
            colored_page[index + 2] = 140;
        }
    }
    std::array<float, 4 * 6 * 4> float_page{};
    for (std::size_t i = 0; i < 4 * 6; ++i) {
        for (std::size_t c = 0; c < 3; ++c)
            float_page[4 * i + c] = static_cast<float>(colored_page[3 * i + c]) / 255.0F;
    }
    const auto colored_pixels = preprocess(
        ImageView{colored_page.data(), colored_page.size(), 4, 6, 3, ImageFormat::UInt8}, config);
    const auto rgba_pixels = preprocess(
        ImageView{float_page.data(), sizeof(float_page), 4, 6, 4, ImageFormat::Float32}, config);
    if (rgba_pixels != colored_pixels || colored_pixels[2 * 6] == colored_pixels[48 + 2 * 6])
        throw std::runtime_error("Nougat did not preserve the cropped RGB channels");

    const float logits[] = {0.1F, 0.2F, 0.3F, 20.0F, 0.3F};
    if (greedy_token(logits, 5) != 2)
        throw std::runtime_error("Nougat must ban UNK and choose the first maximum");
    return 0;
}
