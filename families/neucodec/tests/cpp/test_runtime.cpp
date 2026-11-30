/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/audio.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("Expected bundle, runtime root, input, output, frames");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto frames = std::stoull(argv[5]);
        if (frames < 1 || frames > 250)
            throw std::invalid_argument("Invalid frame count");
        std::vector<std::int32_t> codes(frames);
        std::ifstream input(argv[3], std::ios::binary);
        input.read(reinterpret_cast<char*>(codes.data()), codes.size() * sizeof(std::int32_t));
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Invalid codec token file length");
        const auto result = trtmc::Model::load(argv[1], options)
                                .task<trtmc::AudioCodebookTokensToAudio>()
                                .run({{{codes.data(), codes.size()}, 1, frames}});
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(result.samples().data()),
                     result.samples().size() * sizeof(float));
        output.close();
        if (!output)
            throw std::runtime_error("Could not write NeuCodec PCM output");
        std::cout << nlohmann::json{{"samples", result.samples().size()},
                                    {"rate", result.sample_rate()},
                                    {"channels", result.channels()}}
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
