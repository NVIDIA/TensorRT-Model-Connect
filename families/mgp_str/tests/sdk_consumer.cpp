/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for the MGP-STR end-to-end test.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <trtmc/language.hpp>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* raw) {
    const std::string text(raw);
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0 ||
        value > static_cast<unsigned long long>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("image dimensions must be positive int32 values");
    return static_cast<std::uint32_t>(value);
}

struct ImageBuffer {
    std::vector<float> pixels;
    std::uint32_t height{0};
    std::uint32_t width{0};
};

ImageBuffer read_image(const char* path, const char* h_raw, const char* w_raw) {
    static_assert(sizeof(float) == 4, "input uses float32");
    const auto height = parse_dim(h_raw);
    const auto width = parse_dim(w_raw);
    const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
    if (height > limit / width / 3 / sizeof(float))
        throw std::invalid_argument("image byte count overflows streamsize");
    ImageBuffer buf{std::vector<float>(static_cast<std::size_t>(height) * width * 3), height,
                    width};
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(buf.pixels.data()),
              static_cast<std::streamsize>(buf.pixels.size() * sizeof(float)));
    if (!file || file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("input must contain exactly HEIGHT x WIDTH x 3 float32 values");
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6 || (argc - 3) % 3 != 0) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH [...]\n";
        return 2;
    }
    try {
        auto results = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::ImagesTextToText>();
            if (!task.config_fields().empty())
                throw std::runtime_error("mgp_str must expose zero runtime config fields");
            std::vector<trtmc::ImagesTextToText::Result> out;
            for (int index = 3; index + 2 < argc; index += 3) {
                const auto img = read_image(argv[index], argv[index + 1], argv[index + 2]);
                out.push_back(
                    task.run(trtmc::ImagesTextToTextRequest::from_parts(
                                 {trtmc::ImageInput({img.pixels.data(), img.pixels.size()},
                                                    img.height, img.width),
                                  trtmc::TextPart{""}}),
                             trtmc::Config{}));
            }
            return out;
        }();

        for (const auto& result : results) {
            if (!result.token_ids().empty())
                throw std::runtime_error("mgp_str token_ids must be empty");
            std::cout << "{\"task\":\"images_text_to_text\",\"token_ids\":[],\"text_hex\":\"";
            for (const unsigned char byte : result.text()) {
                char hex[3];
                std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(byte));
                std::cout << hex;
            }
            std::cout << "\"}\n";
        }
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write SDK output");
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
