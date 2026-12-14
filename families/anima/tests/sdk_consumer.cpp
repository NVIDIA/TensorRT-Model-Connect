/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cpp/replay_c.h"
#include "trtmc/trtmc.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>

namespace {
struct Example {
    std::string prompt, negative;
    std::int64_t steps = 4, seed = -1;
    double guidance = 4;
    std::vector<float> initial;
};

trtmc::ImageGenerationResult run(const trtmc::TextToImage& task, const Example& e,
                                 trtmc::Config options = {}) {
    options.add("negative_prompt", e.negative);
    options.add("num_steps", e.steps);
    options.add("seed", e.seed);
    options.add("guidance_scale", e.guidance);
    return task.run({e.prompt, {e.initial.data(), e.initial.size()}}, options);
}
std::vector<float> pixels(const trtmc::ImageGenerationResult& result) {
    if (result.height() != 64 || result.width() != 64 || result.channels() != 3 ||
        result.pixels().size() != 64 * 64 * 3)
        throw std::runtime_error("Anima returned an invalid image");
    return {result.pixels().begin(), result.pixels().end()};
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: test_anima_sdk_cpp BUNDLE ROOT REQUESTS OUT");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        trtmc::LoadOptions load;
        load.runtime_root = argv[2];
        auto results = nlohmann::json::array();
        std::vector<Example> examples;
        std::vector<std::vector<float>> outputs;
        {
            auto task = trtmc::Model::load(argv[1], load).task<trtmc::TextToImage>();
            for (const auto& request : requests) {
                Example e;
                e.prompt = request.at("prompt");
                e.negative = request.at("negative_prompt");
                e.steps = request.at("steps");
                e.guidance = request.at("guidance_scale");
                e.initial.resize(1024);
                std::ifstream input(request.at("initial_file").get<std::string>(),
                                    std::ios::binary);
                if (!input.read(reinterpret_cast<char*>(e.initial.data()), 1024 * sizeof(float)))
                    throw std::runtime_error("cannot read Anima latent fixture");
                outputs.push_back(pixels(run(task, e)));
                const auto& image = outputs.back();
                const auto name = "native-" + std::to_string(results.size()) + ".f32";
                std::ofstream out(std::filesystem::path(argv[4]) / name, std::ios::binary);
                if (!out.write(reinterpret_cast<const char*>(image.data()),
                               image.size() * sizeof(float)))
                    throw std::runtime_error("unable to write output pixels");
                results.push_back({{"file", name},
                                   {"height", 64},
                                   {"width", 64},
                                   {"channels", 3},
                                   {"num_frames", 1}});
                examples.push_back(std::move(e));
            }
            if (examples.empty())
                throw std::runtime_error("no Anima replay cases");
            auto first = examples.front();
            for (int mode = 0; mode < 12; ++mode) {
                auto bad = first;
                trtmc::Config options;
                switch (mode) {
                case 0:
                    options.add("num_samples", std::int64_t{2});
                    break;
                case 1:
                    bad.steps = 0;
                    break;
                case 2:
                    bad.steps = 9;
                    break;
                case 3:
                    options.add("height", std::int64_t{63});
                    break;
                case 4:
                    bad.guidance = std::numeric_limits<double>::quiet_NaN();
                    break;
                case 5:
                    bad.initial.resize(5);
                    break;
                case 6:
                    bad.initial[0] = std::numeric_limits<float>::infinity();
                    break;
                case 7:
                    options.add("cfg_scale", 3.0);
                    break;
                case 8:
                    options.add("sde_gamma", 0.0);
                    break;
                case 9:
                    bad.prompt = std::string(10000, 'a');
                    break;
                case 10:
                    bad.prompt = std::string(1, static_cast<char>(0xff));
                    break;
                case 11:
                    bad.seed = -2;
                    break;
                }
                try {
                    (void)run(task, bad, options);
                    return 1;
                } catch (const trtmc::Error& err) {
                    if (err.code() != TRTMC_INVALID_CONFIG && err.code() != TRTMC_INVALID_ARGUMENT)
                        throw;
                }
            }
            if (pixels(run(task, first)) != outputs.front())
                throw std::runtime_error("Anima state leaked after a rejected request");
            first.initial.clear();
            first.seed = 417;
            if (pixels(run(task, first)) != pixels(run(task, first)))
                throw std::runtime_error("Anima seeded noise is not reproducible");
        }
        // Load each frontend once, sequentially, so the test uses one model's GPU memory.
        std::vector<AnimaReplay> replay;
        for (std::size_t i = 0; i < examples.size(); ++i) {
            const auto& e = examples[i];
            replay.push_back({{e.prompt.data(), e.prompt.size()},
                              {e.negative.data(), e.negative.size()},
                              e.steps,
                              e.guidance,
                              {e.initial.data(), e.initial.size()},
                              {outputs[i].data(), outputs[i].size()}});
        }
        if (!verify_anima_c(argv[1], argv[2], replay.data(), replay.size()))
            throw std::runtime_error("C11 latent replay disagrees with C++17");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
