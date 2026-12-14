/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dia/runtime/pipeline.h"
#include "sdk_consumer.h"
#include "trtmc/runtime/family_loader.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: dia_e2e BUNDLE ROOT INPUTS OUTPUT_DIRECTORY");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IAudioGeneration*>(model.get());
        auto* family = dynamic_cast<trtmc::dia::CodeGenerator*>(model.get());
        if (!task || !family)
            throw std::runtime_error("dia missing audio-generation Task");
        auto results = nlohmann::json::array();
        std::vector<float> first;
        for (const auto& request : requests) {
            trtmc::AudioGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            config.seed = request.at("seed");
            const auto audio = task->generate_audio(request.at("prompt"), config);
            const auto codes = family->generate_codes(request.at("prompt"), config);
            const auto name = "native-" + std::to_string(results.size()) + ".f32";
            std::ofstream out(std::filesystem::path(argv[4]) / name, std::ios::binary);
            out.write(reinterpret_cast<const char*>(audio.samples.data()),
                      audio.samples.size() * sizeof(float));
            if (!out)
                throw std::runtime_error("cannot write PCM fixture");
            results.push_back({{"file", name},
                               {"samples", audio.num_samples},
                               {"sample_rate", audio.sample_rate},
                               {"channels", audio.num_channels},
                               {"codes", codes.values},
                               {"frames", codes.frames}});
            if (first.empty())
                first = audio.samples;
        }
        for (int mode = 0; mode < 8; ++mode) {
            auto prompt = requests[0].at("prompt").get<std::string>();
            trtmc::AudioGenerationConfig config;
            config.max_new_tokens = requests[0].at("max_new_tokens");
            if (mode == 0)
                prompt = "";
            if (mode == 1)
                prompt = std::string(300, 'a');
            if (mode == 2)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 3)
                config.max_new_tokens = 16;
            if (mode == 4)
                config.max_new_tokens = 129;
            if (mode == 5)
                config.talker_max_new_tokens = 1;
            if (mode == 6)
                config.description = "unsupported";
            if (mode == 7)
                config.seed = -2;
            bool rejected = false;
            try {
                task->generate_audio(prompt, config);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("dia accepted an unsupported request");
        }
        trtmc::AudioGenerationConfig config;
        config.max_new_tokens = requests[0].at("max_new_tokens");
        if (task->generate_audio(requests[0].at("prompt"), config).samples != first)
            throw std::runtime_error("dia state leaked after rejected request");
        check_dia_sdk(argv[1], argv[2], requests, results, argv[4]);
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
