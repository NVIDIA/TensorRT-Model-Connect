/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
trtmc::AudioDiffusionConfig config_for(const nlohmann::json& r) {
    trtmc::AudioDiffusionConfig c;
    c.num_steps = r.at("steps");
    c.guidance_scale = r.at("guidance_scale");
    c.negative_prompt = r.at("negative_prompt");
    c.duration_seconds = 2.56F;
    c.seed = 437;
    c.initial_latents.resize(8192);
    std::ifstream input(r.at("initial_file").get<std::string>(), std::ios::binary);
    input.read(reinterpret_cast<char*>(c.initial_latents.data()), 8192 * sizeof(float));
    if (!input)
        throw std::runtime_error("cannot read latent fixture");
    return c;
}
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: audioldm2_e2e BUNDLE ROOT INPUTS OUTPUT_DIRECTORY");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IAudioDiffusionGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("audioldm2 missing audio-diffusion Task");
        auto results = nlohmann::json::array();
        std::vector<float> first;
        for (const auto& r : requests) {
            auto c = config_for(r);
            const auto audio = task->generate_audio(r.at("prompt"), c);
            const auto name = "native-" + std::to_string(results.size()) + ".f32";
            std::ofstream out(std::filesystem::path(argv[4]) / name, std::ios::binary);
            out.write(reinterpret_cast<const char*>(audio.samples.data()),
                      audio.samples.size() * sizeof(float));
            if (!out)
                throw std::runtime_error("cannot write audio fixture");
            results.push_back({{"file", name},
                               {"samples", audio.num_samples},
                               {"sample_rate", audio.sample_rate},
                               {"channels", audio.num_channels}});
            if (first.empty())
                first = audio.samples;
        }
        for (int mode = 0; mode < 13; ++mode) {
            auto prompt = requests[0].at("prompt").get<std::string>();
            auto c = config_for(requests[0]);
            if (mode == 0)
                c.num_steps = -1;
            if (mode == 1)
                c.num_steps = 9;
            if (mode == 2)
                c.duration_seconds = 1;
            if (mode == 3)
                c.duration_seconds = std::numeric_limits<float>::quiet_NaN();
            if (mode == 4)
                c.guidance_scale = .5F;
            if (mode == 5)
                c.guidance_scale = 21;
            if (mode == 6)
                c.guidance_scale = std::numeric_limits<float>::infinity();
            if (mode == 7)
                c.seed = -2;
            if (mode == 8)
                c.initial_latents.resize(8191);
            if (mode == 9)
                c.initial_latents[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 10)
                prompt = std::string(1, static_cast<char>(0xff));
            if (mode == 11)
                prompt = std::string(10000, '?');
            if (mode == 12)
                c.negative_prompt = std::string(1, static_cast<char>(0xff));
            bool rejected = false;
            try {
                task->generate_audio(prompt, c);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("audioldm2 accepted an unsupported request");
        }
        auto c = config_for(requests[0]);
        c.num_steps = 0;
        c.guidance_scale = -1;
        c.duration_seconds = 0;
        if (task->generate_audio(requests[0].at("prompt"), c).samples != first)
            throw std::runtime_error("audioldm2 defaults or recovery changed audio");
        c.num_steps = 1;
        c.initial_latents.clear();
        const auto seeded = task->generate_audio("Rain.", c).samples;
        if (task->generate_audio("Rain.", c).samples != seeded)
            throw std::runtime_error("audioldm2 seeded replay changed audio");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
