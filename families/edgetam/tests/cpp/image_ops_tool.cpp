/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Host CLI helper for verifying EdgeTAM image preprocessing and mask upsampling parity. */

#include "families/edgetam/runtime/image_ops.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::int32_t parse_i32(const char* text) {
    std::size_t consumed = 0;
    const std::string s(text);
    const auto v = std::stoi(s, &consumed);
    if (consumed != s.size() || v <= 0)
        throw std::invalid_argument("expected positive int32: " + s);
    return static_cast<std::int32_t>(v);
}

template <typename T>
std::vector<T> read_exact(const std::string& path, std::size_t count) {
    std::vector<T> data(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in || in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("failed to read exact count from " + path);
    return data;
}

template <typename T>
void write_exact(const std::string& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
    if (!out)
        throw std::runtime_error("failed to write " + path);
}

trtmc::edgetam::PreprocessConfig default_config(std::int32_t image_size) {
    trtmc::edgetam::PreprocessConfig cfg;
    cfg.image_size = image_size;
    cfg.rescale_factor = 1.0 / 255.0;
    cfg.mean = {0.485F, 0.456F, 0.406F};
    cfg.std = {0.229F, 0.224F, 0.225F};
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: " << argv[0] << " <preprocess-u8|preprocess-f32|upsample> ...\n";
            return 2;
        }
        const std::string mode(argv[1]);
        if (mode == "preprocess-u8") {
            if (argc != 7)
                throw std::invalid_argument("preprocess-u8 IN_U8 H W TARGET_SIZE OUT_F32");
            const auto h = parse_i32(argv[3]);
            const auto w = parse_i32(argv[4]);
            const auto s = parse_i32(argv[5]);
            const auto raw = read_exact<std::uint8_t>(argv[2], static_cast<std::size_t>(h) * w * 3);
            const auto out = trtmc::edgetam::preprocess_uint8(raw.data(), h, w, default_config(s));
            write_exact(argv[6], out);
            return 0;
        }
        if (mode == "preprocess-f32") {
            if (argc != 7)
                throw std::invalid_argument("preprocess-f32 IN_F32 H W TARGET_SIZE OUT_F32");
            const auto h = parse_i32(argv[3]);
            const auto w = parse_i32(argv[4]);
            const auto s = parse_i32(argv[5]);
            const auto raw = read_exact<float>(argv[2], static_cast<std::size_t>(h) * w * 3);
            const auto out =
                trtmc::edgetam::preprocess_float32(raw.data(), h, w, default_config(s));
            write_exact(argv[6], out);
            return 0;
        }
        if (mode == "upsample") {
            if (argc != 9)
                throw std::invalid_argument(
                    "upsample IN_F32 NUM_MASKS SRC_H SRC_W DST_H DST_W OUT_F32");
            const auto n = parse_i32(argv[3]);
            const auto sh = parse_i32(argv[4]);
            const auto sw = parse_i32(argv[5]);
            const auto dh = parse_i32(argv[6]);
            const auto dw = parse_i32(argv[7]);
            const auto raw = read_exact<float>(argv[2], static_cast<std::size_t>(n) * sh * sw);
            const auto out =
                trtmc::edgetam::upsample_masks_bilinear(raw.data(), n, {sh, sw}, {dh, dw});
            write_exact(argv[8], out);
            return 0;
        }
        throw std::invalid_argument("unknown mode: " + mode);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
