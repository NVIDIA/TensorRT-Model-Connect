/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("expected BUNDLE RUNTIME_ROOT PCM_F32 SAMPLE_RATE");
        std::ifstream pcm(argv[3], std::ios::binary | std::ios::ate);
        const auto bytes = static_cast<std::streamoff>(pcm.tellg());
        if (!pcm || bytes <= 0 || bytes % sizeof(float) != 0)
            throw std::invalid_argument("expected nonempty float32 PCM");
        std::vector<float> samples(static_cast<std::size_t>(bytes) / sizeof(float));
        pcm.seekg(0);
        if (!pcm.read(reinterpret_cast<char*>(samples.data()), bytes))
            throw std::runtime_error("could not read PCM");

        const auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::AudioToSpeakerEmbedding>();
            const auto rate = static_cast<std::uint32_t>(std::stoul(argv[4]));
            return task.run({{{samples.data(), samples.size()}, rate, 1}});
        }();
        const auto embedding = result.values();
        std::cout << nlohmann::json{
            {"values", std::vector<float>(embedding.begin(), embedding.end())},
            {"embedding_space", result.embedding_space()},
            {"pooling", result.pooling()},
            {"normalization", result.normalization()},
        }.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
