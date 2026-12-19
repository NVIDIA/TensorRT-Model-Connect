/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/audio.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: voice_isolator_e2e BUNDLE RUNTIME_ROOT REQUESTS");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        if (!requests.is_array() || requests.empty() || requests.size() > 8)
            throw std::invalid_argument(
                "voice_isolator fixture count must be between one and eight");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::AudioToAudio>();
        std::vector<std::vector<float>> audio;
        for (const auto& request : requests) {
            std::vector<float> samples(384000);
            std::ifstream file(request.at("input").get<std::string>(), std::ios::binary);
            file.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float));
            if (!file || file.peek() != std::char_traits<char>::eof())
                throw std::invalid_argument("voice_isolator invalid PCM fixture length");
            audio.push_back(std::move(samples));
        }
        for (int kind = 0; kind < 7; ++kind) {
            auto samples = audio[0];
            int count = 384000, rate = 48000, channels = 1;
            const float* pointer = samples.data();
            switch (kind) {
            case 0:
                pointer = nullptr;
                break;
            case 1:
                count = 383999;
                break;
            case 2:
                rate = 16000;
                break;
            case 3:
                samples[0] = std::numeric_limits<float>::quiet_NaN();
                break;
            case 4:
                samples[0] = 1.01F;
                break;
            case 5:
                rate = 0;
                break;
            case 6:
                channels = 2;
                break;
            }
            bool rejected = false;
            try {
                (void)task.run({{{pointer, static_cast<std::size_t>(count)},
                                 static_cast<std::uint32_t>(rate),
                                 static_cast<std::uint32_t>(channels)}});
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("voice_isolator accepted an unsupported request");
        }
        std::vector<std::future<trtmc::AudioGenerationResult>> pending;
        for (std::size_t i = 0; i < audio.size(); ++i)
            pending.push_back(std::async(std::launch::async, [&, i] {
                return task.run({{{audio[i].data(), audio[i].size()}, 48000, 1}});
            }));
        nlohmann::json results = nlohmann::json::array();
        for (std::size_t i = 0; i < audio.size(); ++i) {
            auto result = pending[i].get();
            if (result.samples().size() != 384000 || result.frame_count() != 384000 ||
                result.sample_rate() != 48000 || result.channels() != 1)
                throw std::runtime_error("voice_isolator changed waveform geometry");
            const auto path = requests.at(i).at("output").get<std::string>();
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(result.samples().data()),
                       result.samples().size() * sizeof(float));
            if (!file)
                throw std::runtime_error("voice_isolator cannot write PCM receipt");
            results.push_back({{"samples", result.samples().size()},
                               {"sample_rate", result.sample_rate()},
                               {"channels", result.channels()},
                               {"output", path}});
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
