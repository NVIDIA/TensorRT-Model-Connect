/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            return 1;
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITranscription*>(model.get());
        if (!task)
            return 1;
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto results = nlohmann::json::array();
        std::vector<float> first;
        for (const auto& r : requests) {
            std::vector<float> samples(66560);
            std::ifstream f(r.at("file").get<std::string>(), std::ios::binary);
            f.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float));
            if (!f)
                return 1;
            if (first.empty())
                first = samples;
            trtmc::TranscriptionConfig c;
            c.max_output_tokens = r.at("max_output_tokens");
            const auto out = task->transcribe(samples.data(), samples.size(), c);
            results.push_back({{"text", out.text}, {"token_ids", out.token_ids}});
        }
        for (int mode = 0; mode < 13; ++mode) {
            auto samples = first;
            trtmc::TranscriptionConfig c;
            c.max_output_tokens = requests.at(0).at("max_output_tokens");
            if (mode == 2)
                samples[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                samples[0] = 1.01F;
            if (mode == 4)
                c.input_sample_rate = 8000;
            if (mode == 5)
                c.max_output_tokens = 0;
            if (mode == 6)
                c.max_output_tokens = 129;
            if (mode == 7)
                c.beam_size = 2;
            if (mode == 8)
                c.source_language = "de";
            if (mode == 9)
                c.target_language = "de";
            if (mode == 10)
                c.timestamps = true;
            if (mode == 11)
                c.task = trtmc::TranscriptionTask::kTranslate;
            if (mode == 12)
                c.punctuation = false;
            bool rejected = false;
            try {
                task->transcribe(mode == 0 ? nullptr : samples.data(), mode == 1 ? 66559 : 66560,
                                 c);
            } catch (const trtmc::internal::ConfigError&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("granite_speech_plus invalid request accepted");
            c = {};
            c.max_output_tokens = requests.at(0).at("max_output_tokens");
            const auto recovered = task->transcribe(first.data(), first.size(), c);
            if (recovered.text != results.at(0).at("text") ||
                recovered.token_ids !=
                    results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
                throw std::runtime_error("granite_speech_plus state leaked");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
