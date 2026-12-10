/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_check.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: flint_sdk_check BUNDLE ROOT PROMPT ORACLE_JSON");
        const auto oracle = nlohmann::json::parse(std::ifstream(argv[4]));
        const auto ids = oracle.at("generated_ids").get<std::vector<int32_t>>();
        const auto prefix = oracle.at("prompt_ids").get<std::vector<int32_t>>();
        const auto text = oracle.at("text").get<std::string>();
        const auto budget = oracle.at("max_new_tokens").get<int64_t>();
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
            for (const trtmc::TextContinuationRequest& request :
                 {trtmc::TextContinuationRequest{std::string(argv[3])},
                  trtmc::TextContinuationRequest{prefix}}) {
                auto result = task.run(request, {{"max_new_tokens", budget}});
                auto actual = result.token_ids();
                if (result.text() != text ||
                    !std::equal(actual.begin(), actual.end(), ids.begin(), ids.end()))
                    throw std::runtime_error("Flint C++ output differs from reference");
            }
        }
        if (!flint_check_c(argv[1], argv[2], {prefix.data(), prefix.size()},
                           {ids.data(), ids.size()}, {text.data(), text.size()}, budget))
            throw std::runtime_error(
                "Flint C output, recovery or result lifetime differs from reference");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
