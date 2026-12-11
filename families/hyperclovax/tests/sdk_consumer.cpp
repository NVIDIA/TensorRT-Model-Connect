/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/trtmc.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_hyperclovax_sdk_cpp BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
        auto data = trtmc::Bundle::open(argv[1]).read_section("runtime.json");
        const auto bytes = data.bytes();
        const auto runtime = nlohmann::json::parse(bytes.data(), bytes.data() + bytes.size());
        const auto capacity = runtime.at("max_sequence_length").get<std::int32_t>();
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto limit = request.value("max_new_tokens", int64_t{16});
            const auto prompt = request.at("prompt").get<std::string>();
            trtmc::Config config;
            if (request.contains("max_new_tokens"))
                config.add("max_new_tokens", limit);
            if (request.contains("eos_token_id"))
                config.add("eos_token_id", request.at("eos_token_id").get<std::int64_t>());
            if (request.contains("seed"))
                config.add("seed", request.at("seed").get<std::int64_t>());
            if (request.contains("temperature"))
                config.add("temperature", request.at("temperature").get<double>());
            const auto result = task.run({prompt}, config);
            const auto ids = result.token_ids();
            const auto text = result.text();
            const auto source = request.at("source_ids").get<std::vector<std::int32_t>>();
            const auto by_token = task.run({source}, config);
            if (by_token.text() != text || by_token.token_ids().size() != ids.size() ||
                !std::equal(ids.begin(), ids.end(), by_token.token_ids().begin()))
                throw std::runtime_error("token input changed the result");
            results.push_back({{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
                               {"text", std::string(text)}});
        }
        try {
            (void)task.run({std::vector<std::int32_t>{-1}}, {{"max_new_tokens", std::int64_t{1}}});
            throw std::runtime_error("HyperCLOVAX accepted an invalid token ID");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_ARGUMENT)
                throw;
        }
        for (const auto seed : {std::int64_t{INT32_MIN} - 1, std::int64_t{INT32_MAX} + 1}) {
            try {
                (void)task.run({std::string("a")}, {{"seed", seed}});
                throw std::runtime_error("HyperCLOVAX accepted an out-of-range seed");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_CONFIG)
                    throw;
            }
        }
        for (const auto limit : {capacity, 1000000}) {
            try {
                (void)task.run({std::string("overflow")},
                               {{"max_new_tokens", std::int64_t{limit}}});
                throw std::runtime_error("HyperCLOVAX accepted cache overflow");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_CONFIG)
                    throw;
            }
        }
        const std::string oversized(64 * 1024 + 1, 'a');
        try {
            (void)task.run({oversized});
            throw std::runtime_error("HyperCLOVAX accepted an oversized borrowed prefix");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        const auto& first = requests.at(0);
        const auto recovered =
            task.run({first.at("prompt").get<std::string>()},
                     {{"max_new_tokens", first.at("max_new_tokens").get<std::int64_t>()}});
        const auto recovered_ids = recovered.token_ids();
        if (std::vector<std::int32_t>(recovered_ids.begin(), recovered_ids.end()) !=
            results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("HyperCLOVAX request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
