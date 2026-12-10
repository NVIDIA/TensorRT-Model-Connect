/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: pe_audio_e2e BUNDLE RUNTIME REQUESTS");
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IAudioFeatureExtractor*>(loaded.get());
        if (!task || std::string(task->task()) != "audio_features")
            throw std::runtime_error("PE-Audio feature Task missing");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        nlohmann::json results = nlohmann::json::array();
        std::vector<float> first;
        trtmc::AudioFeatureResult expected;
        for (const auto& input : requests) {
            std::vector<float> audio(96000);
            std::ifstream source(input.get<std::string>(), std::ios::binary);
            source.read(reinterpret_cast<char*>(audio.data()), audio.size() * sizeof(float));
            if (!source)
                throw std::runtime_error("cannot read PCM fixture");
            const auto result = task->extract({{audio.data(), audio.size()}, 48000, 1});
            if (results.empty()) {
                first = audio;
                expected = result;
            }
            results.push_back({{"features", result.features},
                               {"frames", result.frames},
                               {"dim", result.dim},
                               {"sample_rate", result.sample_rate},
                               {"hop_length", result.hop_length}});
        }
        for (int mode = 0; mode < 8; ++mode) {
            auto samples = first;
            trtmc::AudioFeatureRequest request{{samples.data(), samples.size()}, 48000, 1};
            if (mode == 0)
                request.samples = {nullptr, samples.size()};
            if (mode == 1)
                request.samples = {};
            if (mode == 2)
                request.samples = {samples.data(), 95999};
            if (mode == 3) {
                samples.push_back(0);
                request.samples = {samples.data(), samples.size()};
            }
            if (mode == 4)
                request.sample_rate = 44100;
            if (mode == 5)
                request.channels = 2;
            if (mode == 6)
                samples[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 7)
                samples[0] = std::numeric_limits<float>::infinity();
            bool rejected = false;
            try {
                (void)task->extract(request);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("PE-Audio accepted an invalid PCM request");
            const auto result = task->extract({{first.data(), first.size()}, 48000, 1});
            if (result.features != expected.features || result.frames != expected.frames ||
                result.dim != expected.dim)
                throw std::runtime_error("PE-Audio state leaked after rejection");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
