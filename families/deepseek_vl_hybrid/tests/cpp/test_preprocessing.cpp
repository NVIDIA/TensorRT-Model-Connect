/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/image.h"
#include "families/deepseek_vl_hybrid/runtime/json.h"

#include <cmath>
#include <stdexcept>
#include <vector>

int main() {
    using namespace trtmc::deepseek_vl_hybrid;
    using namespace trtmc::internal;
    bool rejected = false;
    try {
        const auto parsed = parse_unique_json(R"({"config":{"capacity":640,"capacity":2048}})");
        (void)parsed;
    } catch (const std::runtime_error& error) {
        rejected =
            std::string_view(error.what()).find("repeats an object key") != std::string_view::npos;
    }
    if (!rejected)
        throw std::runtime_error("Duplicate JSON keys must be rejected");

    // A 2:1 image must retain its full width and have centered padding in both resolutions.
    std::vector<unsigned char> rgb(4 * 2 * 3, 255);
    const ImageView image{rgb.data(), rgb.size(), 2, 4, 3, ImageFormat::UInt8};
    const auto pixels = preprocess(image);
    if (pixels.low.size() != 3 * kLowSize * kLowSize ||
        pixels.high.size() != 3 * kHighSize * kHighSize)
        throw std::runtime_error("Output dimensions differ from the processor");
    if (std::abs(pixels.low.front() - (127.0F / 255.0F - 0.5F) / 0.5F) > 1e-6F ||
        std::abs(pixels.high.front() - (127.0F / 255.0F - 0.48145466F) / 0.26862954F) > 1e-6F)
        throw std::runtime_error("Padding differs from the processor");
    if (pixels.low[192 * kLowSize] != 1.0F ||
        std::abs(pixels.high[512 * kHighSize] - (1.0F - 0.48145466F) / 0.26862954F) > 1e-6F)
        throw std::runtime_error("Content pixels differ from the processor");
}
