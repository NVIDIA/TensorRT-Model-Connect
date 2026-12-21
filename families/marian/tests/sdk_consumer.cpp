/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/text.hpp>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_marian_sdk_cpp BUNDLE RUNTIME_ROOT FIXTURE");
        std::ifstream input(argv[3]);
        const auto fixture = nlohmann::json::parse(input);
        const auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::ConditionalTextGeneration>();
            const trtmc::Config config{{"max_new_tokens", fixture.at("limit").get<std::int64_t>()}};
            try {
                (void)task.run({std::vector<std::int32_t>{-1}}, config);
                throw std::runtime_error("Marian accepted an invalid encoder token");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
            return task.run({fixture.at("source_ids").get<std::vector<std::int32_t>>()}, config);
        }();
        const auto ids = result.token_ids();
        const auto expected = fixture.at("target_ids").get<std::vector<std::int32_t>>();
        if (expected.empty() ||
            !std::equal(ids.begin(), ids.end(), expected.begin(), expected.end()) ||
            result.text() != fixture.at("text").get<std::string>())
            throw std::runtime_error("Marian encoder token input changed the translation");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
