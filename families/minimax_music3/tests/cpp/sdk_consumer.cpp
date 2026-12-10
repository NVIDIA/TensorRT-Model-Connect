/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int check_music_c(const char*, const char*, trtmc_string_view, const trtmc_string_view*,
                             int64_t, int64_t, const float*, size_t, uint32_t, uint32_t);

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "usage: test_minimax_music3_sdk BUNDLE ROOT CASE PCM c|cpp");
        std::ifstream spec(argv[3]);
        const auto input = nlohmann::json::parse(spec);
        const auto lyrics = input.at("lyrics").get<std::string>();
        const auto caption = input.value("description", std::string{});
        const bool with_caption = input.contains("description");
        const auto budget = input.at("max_new_tokens").get<int64_t>();
        const auto seed = input.at("seed").get<int64_t>();
        const auto rate = input.at("sample_rate").get<uint32_t>();
        const auto channels = input.at("channels").get<uint32_t>();
        std::ifstream pcm(argv[4], std::ios::binary | std::ios::ate);
        const auto size = pcm.tellg();
        if (size <= 0 || size % sizeof(float))
            throw std::runtime_error("invalid checkpoint PCM fixture");
        std::vector<float> expected(static_cast<size_t>(size) / sizeof(float));
        pcm.seekg(0);
        if (!pcm.read(reinterpret_cast<char*>(expected.data()), size))
            throw std::runtime_error("incomplete PCM fixture");
        if (std::string_view(argv[5]) == "c") {
            const trtmc_string_view desc{caption.data(), caption.size()};
            if (!check_music_c(argv[1], argv[2], {lyrics.data(), lyrics.size()},
                               with_caption ? &desc : nullptr, budget, seed, expected.data(),
                               expected.size(), rate, channels))
                throw std::runtime_error("C11 result differs from the checkpoint waveform");
        } else if (std::string_view(argv[5]) == "cpp") {
            trtmc::LoadOptions load;
            load.runtime_root = argv[2];
            trtmc::Config config{{"max_new_tokens", budget}, {"seed", seed}};
            if (with_caption)
                config.add("description", caption);
            const auto task = trtmc::Model::load(argv[1], load).task<trtmc::TextToAudio>();
            const auto result = task.run({lyrics}, config);
            const auto samples = result.samples();
            if (result.sample_rate() != rate || result.channels() != channels ||
                !std::equal(samples.begin(), samples.end(), expected.begin(), expected.end()))
                throw std::runtime_error("C++17 result differs from the checkpoint waveform");
        } else {
            throw std::invalid_argument("expected language c or cpp");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
