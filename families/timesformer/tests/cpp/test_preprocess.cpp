/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/timesformer/runtime/preprocess.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    using trtmc::VideoFrameFormat;
    using trtmc::VideoFrameView;
    using trtmc::timesformer::preprocess;
    if (argc == 2 && std::strcmp(argv[1], "--dump") == 0) {
        for (const auto& [h, w] : {std::pair{75, 121}, {351, 225}, {224, 224}, {1024, 256}}) {
            std::vector<std::uint8_t> pixels(static_cast<std::size_t>(h) * w * 3);
            for (std::size_t i = 0; i < pixels.size(); ++i)
                pixels[i] = static_cast<std::uint8_t>((i * 73 + i / 53) % 256);
            const auto output =
                preprocess({pixels.data(), pixels.size(), h, w, VideoFrameFormat::kRgb8});
            std::cout.write(reinterpret_cast<const char*>(output.data()),
                            static_cast<std::streamsize>(output.size() * sizeof(float)));
        }
        return std::cout ? 0 : 1;
    }

    constexpr std::size_t plane = 224 * 224;
    const std::uint8_t rgb[]{255, 0, 115};
    const float floats[]{1.F, 0.F, 115.F / 255.F};
    const auto bytes_output = preprocess({rgb, 3, 1, 1, VideoFrameFormat::kRgb8});
    const auto float_output = preprocess({floats, 3, 1, 1, VideoFrameFormat::kRgbFloat32});
    if (bytes_output.size() != 3 * plane || bytes_output != float_output ||
        std::abs(bytes_output[0] - (1.F - 0.45F) / 0.225F) > 1e-6F ||
        std::abs(bytes_output[plane] + 2.F) > 1e-6F ||
        std::abs(bytes_output[2 * plane] - (115.F / 255.F - 0.45F) / 0.225F) > 1e-6F)
        return 1;

    // Pillow 13.0.0 rounds the vertical pass first for this downsample.
    constexpr int tall_height = 1024, tall_width = 256;
    std::vector<std::uint8_t> tall(tall_height * tall_width * 3);
    for (std::size_t i = 0; i < tall.size(); ++i)
        tall[i] = static_cast<std::uint8_t>((i * 73 + i / 53) % 256);
    const auto tall_output =
        preprocess({tall.data(), tall.size(), tall_height, tall_width, VideoFrameFormat::kRgb8});
    const float tall_pixel = (233.F / 255.F - 0.45F) / 0.225F;
    if (std::abs(tall_output[48 * 224 + 169] - tall_pixel) > 1e-6F)
        return 1;

    const float nonfinite[]{std::numeric_limits<float>::quiet_NaN(), 0.F, 0.F};
    for (const VideoFrameView& bad :
         {VideoFrameView{rgb, 2, 1, 1, VideoFrameFormat::kRgb8},
          VideoFrameView{rgb, 3, 1, 1, static_cast<VideoFrameFormat>(-1)},
          VideoFrameView{nonfinite, 3, 1, 1, VideoFrameFormat::kRgbFloat32},
          VideoFrameView{rgb, 8192 * 3, 1, 8192, VideoFrameFormat::kRgb8}}) {
        try {
            static_cast<void>(preprocess(bad));
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    return 0;
}
