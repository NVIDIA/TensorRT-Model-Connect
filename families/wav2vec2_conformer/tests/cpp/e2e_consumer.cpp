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

namespace {
std::vector<float> read_audio(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() <= 0 || input.tellg() % sizeof(float) != 0)
        throw std::runtime_error("invalid PCM fixture");
    std::vector<float> samples(static_cast<std::size_t>(input.tellg()) / sizeof(float));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float)))
        throw std::runtime_error("cannot read PCM fixture");
    return samples;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: wav2vec2_conformer_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITranscription*>(model.get());
        if (!task || std::string(task->task()) != "transcription")
            throw std::runtime_error(
                "Wav2Vec2 Conformer must expose the abstract transcription Task");
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            auto audio = read_audio(request.at("audio"));
            trtmc::TranscriptionConfig config;
            config.input_sample_rate = 16000;
            config.max_output_tokens = request.at("max_output_tokens");
            const auto result =
                task->transcribe(audio.data(), static_cast<std::int32_t>(audio.size()), config);
            results.push_back({{"token_ids", result.token_ids}, {"text", result.text}});
        }
        const auto& first = requests.at(0);
        auto audio = read_audio(first.at("audio"));
        trtmc::TranscriptionConfig config;
        config.input_sample_rate = 16000;
        config.max_output_tokens = first.at("max_output_tokens");
        for (int mode = 0; mode < 6; ++mode) {
            bool rejected = false;
            auto invalid = config;
            auto corrupted = audio;
            if (mode == 0)
                invalid.input_sample_rate = 8000;
            if (mode == 1)
                invalid.max_output_tokens = 1000000;
            if (mode == 2)
                corrupted[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                corrupted.resize(327761);
            if (mode == 4)
                corrupted.resize(399);
            if (mode == 5)
                invalid.timestamps = true;
            try {
                task->transcribe(corrupted.data(), static_cast<std::int32_t>(corrupted.size()),
                                 invalid);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error(
                    "Wav2Vec2 Conformer accepted an invalid transcription request");
        }
        const auto recovered =
            task->transcribe(audio.data(), static_cast<std::int32_t>(audio.size()), config);
        if (recovered.token_ids != results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("Wav2Vec2 Conformer request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
