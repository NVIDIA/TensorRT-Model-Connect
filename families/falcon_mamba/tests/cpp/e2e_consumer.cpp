/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tokenizer_fixture.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: falcon_mamba_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextContinuation>();
        auto output = [&](trtmc::TextContinuationRequest req, std::int64_t limit) {
            auto value = task.run(req, {{"max_new_tokens", limit}});
            const auto ids = value.token_ids();
            return nlohmann::json{{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
                                  {"text", std::string(value.text())}};
        };
        std::vector<std::string> prompts;
        for (const auto& row : requests)
            prompts.push_back(row.at("prompt").get<std::string>());
        const auto fixture = read_tokenizer_fixture(argv[1], prompts);
        nlohmann::json results = nlohmann::json::array();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const auto& request = requests.at(i);
            const auto limit = request.at("max_new_tokens").get<std::int64_t>();
            const auto& prompt = prompts[i];
            const auto& ids = fixture.prefixes[i];
            auto result = output({prompt}, limit);
            if (output({ids}, limit) != result)
                throw std::runtime_error("Falcon-Mamba text and token prefixes differ");
            result["source_ids"] = ids;
            results.push_back(std::move(result));
        }
        // An invalid request must leave this same loaded Task usable.
        bool rejected = false;
        try {
            (void)output({fixture.overflow_prompt}, fixture.overflow_budget);
        } catch (const trtmc::Error& error) {
            rejected = error.code() == TRTMC_INVALID_ARGUMENT &&
                       std::string_view(error.what())
                               .find("falcon_mamba request exceeds bundle sequence capacity") !=
                           std::string_view::npos;
        }
        if (!rejected)
            throw std::runtime_error("Falcon-Mamba accepted cache overflow");
        const auto& first = requests.at(0);
        auto recovered = output({first.at("prompt").get<std::string>()},
                                first.at("max_new_tokens").get<std::int64_t>());
        if (recovered.at("token_ids") != results.at(0).at("token_ids") ||
            recovered.at("text") != results.at(0).at("text"))
            throw std::runtime_error("Falcon-Mamba request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
