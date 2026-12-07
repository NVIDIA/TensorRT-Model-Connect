/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for ShieldGemma 2 image_to_class_scores. */
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/features.hpp>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* raw) {
    const std::string text(raw);
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || !value || value > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("invalid image dimension");
    return static_cast<std::uint32_t>(value);
}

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

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT RGB_U8 HEIGHT WIDTH [POLICY ...]\n";
        return 2;
    }
    try {
        const auto height = parse_dim(argv[4]);
        const auto width = parse_dim(argv[5]);
        const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
        if (height > limit / width / 3)
            throw std::invalid_argument("image dimensions overflow storage");
        const auto count = static_cast<std::size_t>(height) * width * 3;
        std::vector<std::uint8_t> input(count);
        std::ifstream file(argv[3], std::ios::binary);
        file.read(reinterpret_cast<char*>(input.data()), static_cast<std::streamsize>(count));
        if (!file || file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("input must contain HEIGHT x WIDTH x 3 uint8 RGB bytes");

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::ImageToClassScores>();
        if (task.config_fields().size() != 1 || task.config_fields()[0].name != "policies")
            throw std::runtime_error("ShieldGemma 2 must expose the policies config field");

        trtmc::Config config;
        if (argc > 6) {
            std::vector<std::string> selected;
            for (int i = 6; i < argc; ++i)
                selected.emplace_back(argv[i]);
            config.add("policies", trtmc::ConfigValue(std::move(selected)));
        }

        const auto result =
            task.run({trtmc::ImageInput(trtmc::Span<const std::uint8_t>{input.data(), input.size()},
                                        height, width)},
                     config);
        const auto scores = result.scores();
        const auto labels = result.labels();
        if (scores.empty() || result.kind() != TRTMC_SCORE_PROBABILITY ||
            labels.size() != scores.size()) {
            throw std::runtime_error("ShieldGemma 2 must return labeled probabilities");
        }
        for (float s : scores) {
            if (!std::isfinite(s) || s < 0.0F || s > 1.0F)
                throw std::runtime_error("ShieldGemma 2 score out of [0, 1]");
        }

        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
                  << "{\"task\":\"image_to_class_scores\",\"score_kind\":\"probability\","
                     "\"vocabulary_id\":";
        json_string(result.vocabulary_id());
        std::cout << ",\"labels\":[";
        for (std::size_t i = 0; i < labels.size(); ++i) {
            if (i)
                std::cout << ',';
            json_string(labels[i]);
        }
        std::cout << "],\"scores\":[";
        for (std::size_t i = 0; i < scores.size(); ++i) {
            if (i)
                std::cout << ',';
            std::cout << scores[i];
        }
        std::cout << "]}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write output");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
