/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam_video/runtime/image_ops.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
std::vector<T> read_raw(const std::string& path, std::size_t expected_count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("cannot open input file: " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes != expected_count * sizeof(T))
        throw std::runtime_error("input byte size mismatch for " + path);
    std::vector<T> data(expected_count);
    in.seekg(0);
    if (bytes > 0)
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    if (!in)
        throw std::runtime_error("failed reading input file: " + path);
    return data;
}

template <typename T>
void emit_stdout(const std::vector<T>& data) {
    if (!data.empty()) {
        std::cout.write(reinterpret_cast<const char*>(data.data()),
                        static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
    if (!std::cout.flush())
        throw std::runtime_error("failed writing binary output to stdout");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2)
            throw std::invalid_argument("missing subcommand");
        const std::string mode = argv[1];
        if (mode == "preprocess_u8") {
            if (argc != 6)
                throw std::invalid_argument("usage: preprocess_u8 IN_RAW H W TARGET_SIZE");
            const auto h = std::stoi(argv[3]);
            const auto w = std::stoi(argv[4]);
            const auto target = std::stoi(argv[5]);
            const auto pixels =
                read_raw<std::uint8_t>(argv[2], static_cast<std::size_t>(h) * w * 3U);
            trtmc::internal::ImageView view;
            view.data = pixels.data();
            view.byte_size = pixels.size();
            view.height = static_cast<std::uint32_t>(h);
            view.width = static_cast<std::uint32_t>(w);
            view.channels = 3;
            view.format = trtmc::internal::ImageFormat::UInt8;
            trtmc::edgetam_video::PreprocessConfig cfg;
            cfg.image_size = target;
            emit_stdout(trtmc::edgetam_video::preprocess_frame(view, cfg));
            return 0;
        }
        if (mode == "resize_float_aa") {
            if (argc != 7)
                throw std::invalid_argument("usage: resize_float_aa IN_F32 IN_H IN_W OUT_H OUT_W");
            const auto ih = std::stoi(argv[3]);
            const auto iw = std::stoi(argv[4]);
            const auto oh = std::stoi(argv[5]);
            const auto ow = std::stoi(argv[6]);
            const auto src = read_raw<float>(argv[2], static_cast<std::size_t>(ih) * iw);
            emit_stdout(trtmc::edgetam_video::resize_float_bilinear_aa(src.data(), ih, iw, oh, ow));
            return 0;
        }
        if (mode == "resize_bilinear") {
            if (argc != 8)
                throw std::invalid_argument(
                    "usage: resize_bilinear IN_F32 C IN_H IN_W OUT_H OUT_W");
            const auto c = std::stoi(argv[3]);
            const auto ih = std::stoi(argv[4]);
            const auto iw = std::stoi(argv[5]);
            const auto oh = std::stoi(argv[6]);
            const auto ow = std::stoi(argv[7]);
            const auto src = read_raw<float>(argv[2], static_cast<std::size_t>(c) * ih * iw);
            emit_stdout(trtmc::edgetam_video::resize_float_bilinear_half_pixel(src.data(), c, ih,
                                                                               iw, oh, ow));
            return 0;
        }
        if (mode == "conv4x4") {
            if (argc != 5)
                throw std::invalid_argument("usage: conv4x4 IN_F32 SIZE WEIGHT_BIAS_F32");
            const auto sz = std::stoi(argv[3]);
            const auto src = read_raw<float>(argv[2], static_cast<std::size_t>(sz) * sz);
            const auto wb = read_raw<float>(argv[4], 17U);
            std::array<float, 16> weight{};
            for (std::size_t i = 0; i < 16U; ++i)
                weight[i] = wb[i];
            emit_stdout(trtmc::edgetam_video::conv2d_4x4_stride4(src.data(), sz, weight, wb[16]));
            return 0;
        }
        throw std::invalid_argument("unknown mode: " + mode);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
