/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

namespace {
nlohmann::json output(const trtmc::TextContinuationResult& result) {
    return {{"text", result.text()},
            {"token_ids",
             std::vector<std::int32_t>(result.token_ids().begin(), result.token_ids().end())}};
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: minicpm3_sdk_cpp BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextContinuation>();
        auto tasks = model.tasks();
        if (tasks.size() != 1 || tasks[0].id != task.kTask || tasks[0].major != 1 ||
            tasks[0].minor != 0)
            throw std::runtime_error("minicpm3 must bind text_continuation v1.0");
        auto results = nlohmann::json::array();
        for (const auto& request : requests) {
            const trtmc::Config config{
                {"max_new_tokens", request.at("max_new_tokens").get<std::int64_t>()}};
            auto result = output(task.run({request.at("prompt").get<std::string>()}, config));
            const auto ids = request.at("source_ids").get<std::vector<std::int32_t>>();
            if (output(task.run({ids}, config)) != result)
                throw std::runtime_error("pretokenized MiniCPM3 prefix changed the continuation");
            result["source_ids"] = ids;
            results.push_back(result);
        }
        try {
            task.run({std::string("overflow")}, {{"max_new_tokens", std::int64_t{1000000}}});
            throw std::runtime_error("minicpm3 accepted cache overflow");
        } catch (const trtmc::Error& e) {
            if (e.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        const auto& first = requests.at(0);
        const auto recovered =
            output(task.run({first.at("prompt").get<std::string>()},
                            {{"max_new_tokens", first.at("max_new_tokens").get<std::int64_t>()}}));
        if (recovered.at("token_ids") != results.at(0).at("token_ids") ||
            recovered.at("text") != results.at(0).at("text"))
            throw std::runtime_error("minicpm3 state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
