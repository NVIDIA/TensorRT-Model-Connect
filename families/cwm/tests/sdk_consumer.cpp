/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/core.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        trtmc::TextContinuationRequest request{input.at("input_ids").get<std::vector<int32_t>>()};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::TextContinuation>().run(
            request, {{"max_new_tokens", input.at("max_new_tokens").get<int64_t>()}});
        const auto ids = result.token_ids();
        std::ofstream output(argv[4]);
        output << nlohmann::json(std::vector<int32_t>(ids.begin(), ids.end())).dump();
        output.close();
        if (!output)
            throw std::runtime_error("cannot write CWM response");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
