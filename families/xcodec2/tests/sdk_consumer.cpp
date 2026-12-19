/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/audio.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto frames = std::stoull(argv[5]);
        const auto books = std::stoull(argv[6]);
        if (frames < 1 || frames > 256 || books < 1 || books > 2)
            return 2;
        std::vector<int32_t> codes(frames * books);
        std::ifstream input(argv[3], std::ios::binary);
        input.read(reinterpret_cast<char*>(codes.data()), codes.size() * sizeof(int32_t));
        if (!input || input.peek() != std::char_traits<char>::eof())
            return 2;
        const auto audio = trtmc::Model::load(argv[1], options)
                               .task<trtmc::AudioCodebookTokensToAudio>()
                               .run({{{codes.data(), codes.size()}, books, frames}});
        const auto samples = audio.samples();
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(samples.data()), samples.size() * sizeof(float));
        output.close();
        if (!output)
            return 2;
        std::cout << nlohmann::json{{"samples", samples.size()},
                                    {"rate", audio.sample_rate()},
                                    {"channels", audio.channels()}}
                         .dump()
                  << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
