/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_falcon_h1_sdk_cpp BUNDLE RUNTIME_ROOT REQUESTS_JSON");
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

        nlohmann::json results = nlohmann::json::array();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const auto& request = requests.at(i);
            const auto limit = request.at("max_new_tokens").get<std::int64_t>();
            const auto& prompt = prompts[i];
            const auto ids = request.at("source_ids").get<std::vector<std::int32_t>>();
            auto result = output({prompt}, limit);
            if (output({ids}, limit) != result)
                throw std::runtime_error("Falcon-H1 text and token prefixes differ");
            result["source_ids"] = ids;
            results.push_back(std::move(result));
        }
        // An invalid request must leave this same loaded Task usable.
        bool rejected = false;
        try {
            (void)output({std::string{"overflow"}}, 1000000);
        } catch (const trtmc::Error& error) {
            rejected = error.code() == TRTMC_INVALID_CONFIG;
        }
        if (!rejected)
            throw std::runtime_error("Falcon-H1 accepted cache overflow");
        const auto& first = requests.at(0);
        auto recovered = output({first.at("prompt").get<std::string>()},
                                first.at("max_new_tokens").get<std::int64_t>());
        if (recovered.at("token_ids") != results.at(0).at("token_ids") ||
            recovered.at("text") != results.at(0).at("text"))
            throw std::runtime_error("Falcon-H1 request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
