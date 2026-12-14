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
            throw std::invalid_argument("usage: fun_asr_nano_e2e BUNDLE RUNTIME REQUESTS");
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITranscription*>(loaded.get());
        if (!task || std::string(task->task()) != "transcription")
            throw std::runtime_error("FunASR transcription Task missing");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        nlohmann::json results = nlohmann::json::array();
        std::vector<float> first;
        trtmc::TranscriptionConfig original;
        trtmc::TextResult expected;
        for (const auto& input : requests) {
            const int count = input.at("samples");
            if (count < 400 || count > 64000)
                throw std::invalid_argument("invalid PCM fixture size");
            std::vector<float> audio(count);
            std::ifstream source(input.at("file").get<std::string>(), std::ios::binary);
            source.read(reinterpret_cast<char*>(audio.data()), audio.size() * sizeof(float));
            if (!source)
                throw std::runtime_error("cannot read PCM fixture");
            trtmc::TranscriptionConfig config;
            config.input_sample_rate = 16000;
            config.max_output_tokens = input.at("max_new_tokens");
            config.source_language = input.at("language");
            const auto result = task->transcribe(audio.data(), count, config);
            if (results.empty()) {
                first = audio;
                original = config;
                expected = result;
            }
            results.push_back({{"text", result.text}, {"token_ids", result.token_ids}});
        }
        for (int mode = 0; mode < 14; ++mode) {
            auto samples = first;
            auto config = original;
            const float* ptr = samples.data();
            int count = static_cast<int>(samples.size());
            if (mode == 0)
                ptr = nullptr;
            if (mode == 1)
                count = 399;
            if (mode == 2) {
                samples.resize(64001);
                ptr = samples.data();
                count = 64001;
            }
            if (mode == 3)
                config.input_sample_rate = 44100;
            if (mode == 4)
                config.source_language = "de";
            if (mode == 5)
                config.max_output_tokens = 0;
            if (mode == 6)
                config.max_output_tokens = 225;
            if (mode == 7)
                config.beam_size = 2;
            if (mode == 8)
                config.timestamps = true;
            if (mode == 9)
                config.task = trtmc::TranscriptionTask::kTranslate;
            if (mode == 10)
                samples[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 11)
                config.punctuation = false;
            if (mode == 12)
                config.target_language = "de";
            if (mode == 13)
                config.lcs_merge = true;
            bool rejected = false;
            try {
                (void)task->transcribe(ptr, count, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("FunASR accepted invalid PCM or transcription settings");
            const auto recovered =
                task->transcribe(first.data(), static_cast<int>(first.size()), original);
            if (recovered.token_ids != expected.token_ids || recovered.text != expected.text)
                throw std::runtime_error("FunASR state leaked after rejection");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
