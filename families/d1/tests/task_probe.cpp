/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Runs the public structured_decision Task of a d1 bundle on a record file and prints every
// result, the call times and the shared libraries the process loaded:
//   d1_task_probe BUNDLE RUNTIME_ROOT RECORD [ITERATIONS]
#include "families/d1/runtime/media_io.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"
#include "trtmc/task.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <set>

int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument(
                "usage: d1_task_probe BUNDLE RUNTIME_ROOT RECORD [ITERATIONS]");
        const int iterations = argc == 5 ? std::stoi(argv[4]) : 1;
        if (iterations < 1 || iterations > 1000)
            throw std::invalid_argument("ITERATIONS must be from 1 to 1000");
        trtmc::BundleReader reader(argv[1]);
        auto loaded = trtmc::load_task(reader, argv[2]);
        auto* model = dynamic_cast<trtmc::IStructuredDecision*>(loaded.get());
        if (!model)
            throw std::runtime_error("bundle does not expose structured_decision");
        const auto request = trtmc::d1::read_request(argv[3]);
        nlohmann::ordered_json results = nlohmann::ordered_json::array();
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            const auto result = model->decide(request);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            nlohmann::ordered_json scores = nlohmann::ordered_json::array();
            for (const auto& score : result.scores)
                scores.push_back({{"question_id", score.question_id},
                                  {"option_ids", score.option_ids},
                                  {"logits", score.logits},
                                  {"probabilities", score.probabilities}});
            results.push_back({{"response", nlohmann::ordered_json::parse(result.document)},
                               {"scores", scores},
                               {"input_tokens", result.input_tokens},
                               {"public_task_call_wall_ms", ms}});
        }
        std::ifstream maps("/proc/self/maps");
        std::set<std::string> libraries;
        std::string line;
        while (std::getline(maps, line)) {
            const auto slash = line.find('/');
            if (slash != std::string::npos && line.find(".so", slash) != std::string::npos)
                libraries.insert(std::filesystem::path(line.substr(slash)).filename().string());
        }
        std::cout << nlohmann::ordered_json({{"results", results}, {"loaded_libraries", libraries}})
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
