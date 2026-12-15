/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/action.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TrajectoryToControlPredictions>();
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        const auto states = input.at("states").get<std::vector<float>>();
        const auto actions = input.at("actions").get<std::vector<float>>();
        const auto returns = input.at("returns_to_go").get<std::vector<float>>();
        const auto times = input.at("timesteps").get<std::vector<int64_t>>();
        const auto mask = input.at("attention_mask").get<std::vector<uint8_t>>();
        const auto rows = times.size();
        const auto state_dim = input.at("state_dim").get<uint64_t>();
        const auto action_dim = input.at("action_dim").get<uint64_t>();
        const trtmc::TrajectoryToControlPredictionsRequest request{
            {{states.data(), states.size()}, rows, state_dim},
            {{actions.data(), actions.size()}, rows, action_dim},
            {{returns.data(), returns.size()}, rows, 1},
            {times.data(), times.size()},
            {mask.data(), mask.size()}};
        auto result = task.run(request);
        nlohmann::json output;
        auto store = [&](const char* key, trtmc::FloatMatrixView matrix) {
            output[key] = {
                {"rows", matrix.rows},
                {"columns", matrix.columns},
                {"values", std::vector<float>(matrix.values.begin(), matrix.values.end())}};
        };
        store("states", result.states());
        store("actions", result.actions());
        store("returns_to_go", result.returns_to_go());
        std::ofstream(argv[4]) << output.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
