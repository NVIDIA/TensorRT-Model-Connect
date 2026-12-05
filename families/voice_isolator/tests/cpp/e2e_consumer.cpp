/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: voice_isolator_e2e BUNDLE RUNTIME_ROOT REQUESTS");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        if (!requests.is_array() || requests.empty() || requests.size() > 8)
            throw std::invalid_argument(
                "voice_isolator fixture count must be between one and eight");
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ISpeechToSpeech*>(loaded.get());
        if (!task || std::string(task->task()) != "speech_to_speech")
            throw std::runtime_error("voice_isolator does not expose ISpeechToSpeech");
        std::vector<std::vector<float>> audio;
        for (const auto& request : requests) {
            std::vector<float> samples(384000);
            std::ifstream file(request.at("input").get<std::string>(), std::ios::binary);
            file.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float));
            if (!file || file.peek() != std::char_traits<char>::eof())
                throw std::invalid_argument("voice_isolator invalid PCM fixture length");
            audio.push_back(std::move(samples));
        }
        for (int kind = 0; kind < 8; ++kind) {
            auto samples = audio[0];
            auto config = trtmc::SpeechToSpeechConfig{};
            int count = 384000, rate = 48000;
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
                config.seed = 42;
                break;
            case 6:
                config.tail_frames = 1;
                break;
            case 7:
                config.max_new_tokens = 1;
                break;
            }
            bool rejected = false;
            try {
                (void)task->speak(pointer, count, config, rate);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("voice_isolator accepted an unsupported request");
        }
        std::vector<std::future<trtmc::AudioResult>> pending;
        for (std::size_t i = 0; i < audio.size(); ++i)
            pending.push_back(std::async(std::launch::async, [&, i] {
                return task->speak(audio[i].data(), static_cast<std::int32_t>(audio[i].size()), {},
                                   48000);
            }));
        nlohmann::json results = nlohmann::json::array();
        for (std::size_t i = 0; i < audio.size(); ++i) {
            auto result = pending[i].get();
            if (result.samples.size() != 384000 || result.num_samples != 384000 ||
                result.sample_rate != 48000 || result.num_channels != 1)
                throw std::runtime_error("voice_isolator changed waveform geometry");
            const auto path = requests.at(i).at("output").get<std::string>();
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(result.samples.data()),
                       result.samples.size() * sizeof(float));
            if (!file)
                throw std::runtime_error("voice_isolator cannot write PCM receipt");
            results.push_back({{"samples", result.num_samples},
                               {"sample_rate", result.sample_rate},
                               {"channels", result.num_channels},
                               {"output", path}});
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
