/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/audio.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: vits_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_DIRECTORY");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToSpeech>();
        nlohmann::json results = nlohmann::json::array();
        std::vector<float> first_samples;
        for (const auto& request : requests) {
            trtmc::Config config{{"seed", request.at("seed").get<std::int64_t>()}};
            auto result = task.run({request.at("text").get<std::string>()}, config);
            const auto samples = result.samples();
            if (result.channels() != 1 || result.sample_rate() != 16000 || samples.empty())
                throw std::runtime_error("vits invalid public speech result");
            if (results.empty())
                first_samples.assign(samples.begin(), samples.end());
            const auto name = "samples-" + std::to_string(results.size()) + ".f32";
            const auto path = std::filesystem::path(argv[4]) / name;
            std::ofstream output(path, std::ios::binary);
            output.write(reinterpret_cast<const char*>(samples.data()),
                         samples.size() * sizeof(float));
            if (!output)
                throw std::runtime_error("cannot save native speech samples");
            results.push_back({{"file", name},
                               {"sample_rate", result.sample_rate()},
                               {"channels", result.channels()},
                               {"samples", samples.size()}});
        }
        const auto& first = requests.at(0);
        for (int mode = 0; mode < 7; ++mode) {
            trtmc::TextToSpeechRequest input{first.at("text").get<std::string>()};
            trtmc::Config config;
            if (mode == 6)
                config.add("seed", true);
            else
                config.add("seed",
                           mode == 0 ? std::int64_t{-1} : first.at("seed").get<std::int64_t>());
            if (mode == 1)
                config.add("unknown", std::int64_t{1});
            if (mode == 2)
                input.text.clear();
            if (mode == 3)
                input.text = "!!!";
            if (mode == 4)
                input.language = "fra";
            if (mode == 5)
                input.text = std::string(1000, 'a');
            bool rejected = false;
            try {
                task.run(input, config);
            } catch (const trtmc::Error&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("vits accepted an invalid speech request");
        }
        trtmc::Config config{{"seed", first.at("seed").get<std::int64_t>()}};
        auto recovered = task.run({first.at("text").get<std::string>()}, config);
        const auto samples = recovered.samples();
        if (std::vector<float>(samples.begin(), samples.end()) != first_samples)
            throw std::runtime_error("vits state leaked after a rejected speech request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
