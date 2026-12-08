/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs EoMT image operations on raw files so tests/test_image_ops.py can compare them against
// Transformers' get_size_with_aspect_ratio, torchvision's uint8 antialiased bilinear resize,
// EomtImageProcessorFast, and torch.nn.functional.interpolate.
//
//   size       H W SHORTEST LONGEST
//   resize     IN.u8  H W OUT_H OUT_W OUT.u8
//   preprocess IN.u8  H W CANVAS_H CANVAS_W SHORTEST LONGEST RESCALE M0 M1 M2 S0 S1 S2 OUT.f32
//   argmax     IN.f32 CLASSES SCORE_H SCORE_W VALID_H VALID_W OUT_H OUT_W OUT.i32

#include "families/eomt/runtime/image_ops.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::int32_t integer(const char* text) {
    std::size_t consumed = 0;
    const auto value = std::stol(text, &consumed);
    if (text[consumed] != '\0' || value <= 0 || value > 1 << 20)
        throw std::invalid_argument(std::string("invalid size: ") + text);
    return static_cast<std::int32_t>(value);
}

float number(const char* text) {
    std::size_t consumed = 0;
    const auto value = std::stof(text, &consumed);
    if (text[consumed] != '\0')
        throw std::invalid_argument(std::string("invalid number: ") + text);
    return value;
}

template <class T>
std::vector<T> read(const char* path, std::size_t count) {
    std::vector<T> values(count);
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(count * sizeof(T)));
    if (!file || file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error(std::string("input size does not match the stated shape: ") +
                                 path);
    return values;
}

template <class T>
void write(const char* path, const std::vector<T>& values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (!file)
        throw std::runtime_error(std::string("cannot write ") + path);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "size" && argc == 6) {
            const auto target = trtmc::eomt::processed_size({integer(argv[2]), integer(argv[3])},
                                                            integer(argv[4]), integer(argv[5]));
            std::cout << target.height << ' ' << target.width << '\n';
            return 0;
        }
        if (mode == "resize" && argc == 8) {
            const auto height = integer(argv[3]), width = integer(argv[4]);
            const auto input =
                read<std::uint8_t>(argv[2], static_cast<std::size_t>(height) * width * 3);
            write(argv[7],
                  trtmc::eomt::resize_uint8_antialias(input.data(), {height, width},
                                                      {integer(argv[5]), integer(argv[6])}));
            return 0;
        }
        if (mode == "preprocess" && argc == 17) {
            const auto height = integer(argv[3]), width = integer(argv[4]);
            const auto input =
                read<std::uint8_t>(argv[2], static_cast<std::size_t>(height) * width * 3);
            trtmc::eomt::PreprocessConfig config;
            config.height = integer(argv[5]);
            config.width = integer(argv[6]);
            config.shortest_edge = integer(argv[7]);
            config.longest_edge = integer(argv[8]);
            config.rescale_factor = std::stod(argv[9]);
            config.mean = {number(argv[10]), number(argv[11]), number(argv[12])};
            config.std = {number(argv[13]), number(argv[14]), number(argv[15])};
            trtmc::eomt::ImageSize resized{};
            write(argv[16], trtmc::eomt::preprocess(input.data(), height, width, config, &resized));
            std::cout << resized.height << ' ' << resized.width << '\n';
            return 0;
        }
        if (mode == "argmax" && argc == 11) {
            const auto classes = integer(argv[3]);
            const auto score_h = integer(argv[4]), score_w = integer(argv[5]);
            const auto valid_h = integer(argv[6]), valid_w = integer(argv[7]);
            const auto out_h = integer(argv[8]), out_w = integer(argv[9]);
            const auto scores =
                read<float>(argv[2], static_cast<std::size_t>(classes) * score_h * score_w);
            write(argv[10],
                  trtmc::eomt::unpad_resize_argmax(scores.data(), classes, {score_h, score_w},
                                                   {valid_h, valid_w}, {out_h, out_w}));
            return 0;
        }
        std::cerr << "usage: see header of image_ops_tool.cpp\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
