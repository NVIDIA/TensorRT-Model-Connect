/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/text.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_glm_sdk_cpp BUNDLE RUNTIME_ROOT FIXTURE");
        std::ifstream file(argv[3]);
        const auto sample = nlohmann::json::parse(file);
        const trtmc::Config controls{{"max_new_tokens", sample.at("limit").get<int64_t>()}};
        const auto result = [&] {
            trtmc::LoadOptions load;
            load.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], load);
            auto task = model.task<trtmc::TextContinuation>();
            const auto ids = sample.at("prefix_ids").get<std::vector<int32_t>>();

            try {
                (void)task.run({std::vector<int32_t>{-1}}, controls);
                throw std::runtime_error("accepted a negative prefix token");
            } catch (const trtmc::Error& e) {
                if (e.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
            return task.run({ids}, controls);
        }();
        const auto ids = result.token_ids();
        if (std::vector<int32_t>(ids.begin(), ids.end()) !=
                sample.at("ids").get<std::vector<int32_t>>() ||
            result.text() != sample.at("text").get<std::string>())
            throw std::runtime_error("C++ prefix-ID result differs from the text CLI");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
