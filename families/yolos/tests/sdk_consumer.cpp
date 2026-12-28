/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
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

template <class Call>
void expect_error(trtmc_status expected, Call call) {
    try {
        call();
    } catch (const trtmc::Error& error) {
        if (error.code() == expected)
            return;
        throw;
    }
    throw std::runtime_error("YOLOS accepted an invalid request");
}

trtmc::DetectedBoxesResult detect(const char* bundle, const char* runtime, const char* raw,
                                  std::uint32_t height, std::uint32_t width) {
    std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3);
    std::ifstream file(raw, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Expected exactly HEIGHT x WIDTH x 3 float32 values");

    trtmc::LoadOptions options;
    options.runtime_root = runtime;
    const auto model = trtmc::Model::load(bundle, options);
    if (!model.supports<trtmc::ImageToBoxes>() || model.tasks().size() != 1 ||
        model.info().bundle_task != trtmc::ImageToBoxes::kTask)
        throw std::runtime_error("Unexpected YOLOS Task bindings");
    const auto task = model.task<trtmc::ImageToBoxes>();
    if (!task.config_fields().empty())
        throw std::runtime_error("YOLOS should expose no runtime configuration fields");

    const trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
    auto first = task.run({image});
    const auto view = first.view();
    if (!view.count || !view.boxes || view.image_height != height || view.image_width != width)
        throw std::runtime_error("Expected YOLOS detections in the original image");

    const trtmc::ImageInput empty(trtmc::Span<const float>{}, 0, 0);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({empty}); });
    const trtmc::ImageInput truncated({pixels.data(), pixels.size() - 1}, height, width);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({truncated}); });
    const std::uint8_t bytes[] = {0, 0, 0};
    const trtmc::ImageInput rgb8(trtmc::Span<const std::uint8_t>{bytes}, 1, 1);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({rgb8}); });
    for (float value : {std::numeric_limits<float>::infinity(), 1.1F}) {
        const float pixel[] = {0, value, 0};
        const trtmc::ImageInput invalid(trtmc::Span<const float>{pixel}, 1, 1);
        expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({invalid}); });
    }
    expect_error(TRTMC_INVALID_CONFIG, [&] { task.run({image}, {{"threshold", 0.1}}); });

    std::fill(pixels.begin(), pixels.end(), 0.0F);
    const auto black = task.run({image}, trtmc::Config{});
    const auto blank = black.view();
    if (blank.count != 0 || blank.image_height != height || blank.image_width != width)
        throw std::runtime_error("Empty YOLOS detections must retain the input dimensions");
    return first;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("usage: BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH");
        const int height = std::stoi(argv[4]);
        const int width = std::stoi(argv[5]);
        if (height <= 0 || width <= 0 ||
            static_cast<std::size_t>(height) > SIZE_MAX / width / 3 / sizeof(float))
            throw std::invalid_argument("Invalid image dimensions");

        // Only the first result survives the input, second result, Task and model.
        const auto result = detect(argv[1], argv[2], argv[3], height, width);
        const auto view = result.view();
        if (!view.count || !view.boxes || view.image_height != static_cast<std::uint32_t>(height) ||
            view.image_width != static_cast<std::uint32_t>(width))
            throw std::runtime_error("Invalid retained YOLOS result");
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (std::uint64_t i = 0; i < view.count; ++i) {
            const auto& item = view.boxes[i];
            std::cout << item.class_id << ' ' << item.score << ' ' << item.box.x_min << ' '
                      << item.box.y_min << ' ' << item.box.x_max << ' ' << item.box.y_max << '\n';
        }
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
