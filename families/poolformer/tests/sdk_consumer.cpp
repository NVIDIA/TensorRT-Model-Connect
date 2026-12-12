/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Direct header-only public C++17 SDK caller for image_to_class_scores. No family headers.
// Usage: BUNDLE RUNTIME_ROOT WIDTH HEIGHT RGB_U8_FILE
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/trtmc.hpp>
#include <vector>

namespace {

void json_string(std::string_view value) {
    std::cout << '"';
    for (const unsigned char byte : value) {
        if (byte == '"' || byte == '\\')
            std::cout << '\\' << static_cast<char>(byte);
        else if (byte < 32)
            std::cout << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                      << static_cast<unsigned>(byte) << std::dec << std::setfill(' ');
        else
            std::cout << static_cast<char>(byte);
    }
    std::cout << '"';
}

std::uint32_t parse_u32(const char* text) {
    std::size_t used = 0;
    const std::string str(text);
    const unsigned long val = std::stoul(str, &used);
    if (used != str.size() || val == 0 || val > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("dimension must be a positive uint32");
    return static_cast<std::uint32_t>(val);
}

std::vector<std::uint8_t> read_rgb(const char* path, std::size_t expected_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (!file || size < 0 || static_cast<std::size_t>(size) != expected_bytes)
        throw std::invalid_argument("RGB input size does not match width * height * 3");
    file.seekg(0);
    std::vector<std::uint8_t> bytes(expected_bytes);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(expected_bytes));
    if (!file)
        throw std::runtime_error("failed to read RGB bytes");
    return bytes;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT WIDTH HEIGHT RGB_U8_FILE\n";
        return 2;
    }
    try {
        const auto width = parse_u32(argv[3]);
        const auto height = parse_u32(argv[4]);
        const auto bytes = read_rgb(argv[5], static_cast<std::size_t>(width) *
                                                 static_cast<std::size_t>(height) * 3U);

        trtmc::LoadOptions options{};
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        if (!model.supports<trtmc::ImageToClassScores>())
            throw std::runtime_error("loaded model does not support image_to_class_scores");

        const auto task = model.task<trtmc::ImageToClassScores>();
        if (!task.config_fields().empty())
            throw std::runtime_error("poolformer unexpectedly advertises config fields");

        const trtmc::ImageInput image(trtmc::Span<const std::uint8_t>{bytes.data(), bytes.size()},
                                      height, width, 3);
        const auto result = task.run({image});
        if (result.kind() != TRTMC_SCORE_LOGIT)
            throw std::runtime_error("expected logit score kind");
        const auto scores = result.scores();
        if (scores.empty())
            throw std::runtime_error("empty classification scores");
        const auto labels = result.labels();

        std::size_t best = 0;
        for (std::size_t i = 1; i < scores.size(); ++i) {
            if (scores[i] > scores[best])
                best = i;
        }
        std::cout << "{\"score_kind\":\"logit\",\"count\":" << scores.size()
                  << ",\"top_class\":" << best << ",\"top_label\":";
        json_string(best < labels.size() ? labels[best] : std::string_view{});
        std::cout << ",\"scores\":[" << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < scores.size(); ++i) {
            if (i > 0)
                std::cout << ',';
            std::cout << scores[i];
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
