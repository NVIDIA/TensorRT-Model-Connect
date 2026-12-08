/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for EdgeTAM: exercises trtmc::ImagePointsToMasks (point mode) or
 * trtmc::ImageBoxToMasks (box mode) on one float32 RGB image, writes [3, H, W] mask logits to
 * OUT_MASKS and prints one JSON summary line to stdout. */
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <trtmc/perception.hpp>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* argument) {
    const std::string text(argument);
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || !value || value > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("image dimensions must be positive int32 values");
    return static_cast<std::uint32_t>(value);
}

float parse_f32(const char* argument) {
    const std::string text(argument);
    std::size_t consumed = 0;
    const float value = std::stof(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value))
        throw std::invalid_argument("expected finite float32");
    return value;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2)
            throw std::invalid_argument("mode must be point or box");
        const std::string mode(argv[1]);
        const bool is_box = (mode == "box");
        if ((!is_box && (mode != "point" || argc != 11)) || (is_box && argc != 12))
            throw std::invalid_argument("invalid arguments");

        static_assert(sizeof(float) == 4, "input uses float32");
        const auto height = parse_dim(argv[5]);
        const auto width = parse_dim(argv[6]);
        const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
        if (height > limit / width / 3 / sizeof(float))
            throw std::invalid_argument("image byte count overflows");
        const auto count = static_cast<std::size_t>(height) * width * 3;
        std::vector<float> input(count);
        std::ifstream file(argv[4], std::ios::binary);
        file.read(reinterpret_cast<char*>(input.data()),
                  static_cast<std::streamsize>(count * sizeof(float)));
        if (!file || file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("input must contain exactly H x W x 3 RGB float32 values");

        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[3];
            auto model = trtmc::Model::load(argv[2], options);
            const auto image = trtmc::ImageInput({input.data(), input.size()}, height, width);
            if (!is_box) {
                const auto task = model.task<trtmc::ImagePointsToMasks>();
                if (!task.config_fields().empty())
                    throw std::runtime_error("EdgeTAM must expose zero runtime Config fields");
                const trtmc::PointPrompt prompt{{parse_f32(argv[7]), parse_f32(argv[8])},
                                                std::string(argv[9]) != "0"};
                return task.run({image, {&prompt, 1}});
            }
            const auto task = model.task<trtmc::ImageBoxToMasks>();
            const trtmc::PixelBox box{parse_f32(argv[7]), parse_f32(argv[8]), parse_f32(argv[9]),
                                      parse_f32(argv[10])};
            return task.run({image, box});
        }();
        input.clear();
        input.shrink_to_fit();

        const auto view = result.view();
        if (view.mask_count != 3 || view.height != height || view.width != width ||
            view.value_count != static_cast<std::uint64_t>(3) * height * width ||
            view.iou_count != 3 || view.kind != TRTMC_MASK_LOGITS)
            throw std::runtime_error("unexpected EdgeTAM mask result geometry");

        std::ofstream masks(argv[is_box ? 11 : 10], std::ios::binary);
        masks.write(reinterpret_cast<const char*>(view.masks),
                    static_cast<std::streamsize>(view.value_count * sizeof(float)));
        masks.close();
        if (!masks)
            throw std::runtime_error("unable to write masks output");

        std::cout << std::setprecision(9) << "{\"task\":\""
                  << (is_box ? TRTMC_TASK_IMAGE_BOX_TO_MASKS : TRTMC_TASK_IMAGE_POINTS_TO_MASKS)
                  << "\",\"num_masks\":" << view.mask_count << ",\"height\":" << view.height
                  << ",\"width\":" << view.width << ",\"low_res_height\":" << view.low_res_height
                  << ",\"low_res_width\":" << view.low_res_width << ",\"iou_scores\":[";
        for (std::uint64_t i = 0; i < view.iou_count; ++i)
            std::cout << (i ? "," : "") << view.predicted_iou[i];
        std::cout << "]}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write JSON summary");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
