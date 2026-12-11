/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/chrono_sdnq/runtime/sampling.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[1]) >> input;
        trtmc::chrono_sdnq::UniPCFlowState scheduler;
        scheduler.sigmas = input.at("sigma").get<std::vector<float>>();
        scheduler.timesteps = input.at("time").get<std::vector<float>>();
        auto sample = input.at("sample").get<std::vector<float>>();
        auto velocities = input.at("velocities").get<std::vector<std::vector<float>>>();
        if (scheduler.timesteps.size() != velocities.size() ||
            scheduler.sigmas.size() != velocities.size() + 1)
            return 2;
        std::vector<std::vector<float>> results;
        std::vector<float> next(sample.size());
        for (size_t step = 0; step < velocities.size(); ++step) {
            if (velocities[step].size() != sample.size())
                return 2;
            scheduler.step(velocities[step].data(), sample.data(), next.data(), sample.size(),
                           static_cast<int32_t>(step));
            sample.swap(next);
            results.push_back(sample);
        }
        std::ofstream output(argv[2]);
        output << nlohmann::json{{"values", results}}.dump();
        output.close();
        if (!output)
            throw std::runtime_error(std::string("cannot write scheduler results to ") + argv[2]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
