/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_mobile_rec/runtime/recognizer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace trtmc;
using namespace trtmc::pp_ocrv5_mobile_rec;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void vocabulary() {
    std::string json = "[\"blank\"";
    for (int index = 1; index < kClasses; ++index)
        json += ",\"é\"";
    json += "]";
    const auto labels = parse_characters({json.data(), json.size()});
    require(labels.size() == kClasses && labels[1] == labels[2], "duplicate labels changed");
    json.push_back('\0');
    json += "unexpected suffix";
    try {
        parse_characters({json.data(), json.size()});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("vocabulary accepted a NUL followed by extra data");
}

void wide_line_resize() {
    constexpr std::uint32_t width = 128 * 1024;
    std::vector<std::uint8_t> line(static_cast<std::size_t>(width) * 3);
    for (std::size_t i = 0; i < line.size(); ++i)
        line[i] = static_cast<std::uint8_t>(i);
    const auto resized =
        preprocess({line.data(), line.size(), 1, width, 3, internal::ImageFormat::UInt8});
    require(resized.width == kMaxWidth && resized.image_width == kMaxWidth,
            "wide crop did not reach the width cap");
    for (int channel = 0; channel < 3; ++channel) {
        const auto plane = resized.values.data() + channel * kHeight * kMaxWidth;
        for (int y = 1; y < kHeight; ++y)
            require(std::equal(plane, plane + kMaxWidth, plane + y * kMaxWidth),
                    "a single source row must produce identical output rows");
    }
}

int main() {
    vocabulary();
    wide_line_resize();
    const std::uint8_t rgb[]{255, 128, 0};
    const Pixels image = preprocess({rgb, sizeof(rgb), 1, 1, 3, internal::ImageFormat::UInt8});
    const auto plane = kPadWidth * kHeight;
    require(image.width == kPadWidth && image.image_width == 48, "unexpected aspect ratio or pad");
    require(image.values[0] == 1 && std::abs(image.values[plane] - 1.0F / 255) < 1e-6F &&
                image.values[2 * plane] == -1,
            "RGB channel order or normalization differs");
    require(image.values[47] == 1 && image.values[48] == 0, "right pad must be normalized zero");

    const std::vector<std::string> labels{"blank", "é", "ß"};
    const std::vector<float> scores{0, 4, 0, 0, 4, 0, 4, 0, 0, 0, 4, 0, 0, 4, 4, 4, 0, 0, 0, 1, 4};
    const auto result = collapse_ctc({scores.data(), scores.size()}, labels);
    require(result.text == "ééß" && result.token_ids == std::vector<std::int32_t>{1, 1, 2},
            "CTC must collapse repeats before dropping blanks and use the first tied index");
    const float nonfinite = std::numeric_limits<float>::infinity();
    const float invalid[]{0, 1, nonfinite};
    try {
        collapse_ctc({invalid, 3}, labels);
    } catch (const std::runtime_error&) {
        return 0;
    }
    throw std::runtime_error("non-finite scores were accepted");
}
