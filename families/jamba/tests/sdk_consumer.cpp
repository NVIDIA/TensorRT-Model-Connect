/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/jamba/runtime/tokenizer.h"
#include "trtmc/trtmc.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

// Independently load and invoke the model through the C11 interface.
extern "C" int verify_jamba_c(const char* bundle, const char* runtime, trtmc_string_view oversized,
                              trtmc_string_view prompt, trtmc_i32_view prefix, std::int64_t limit,
                              trtmc_i32_view expected_ids, trtmc_string_view expected_text);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_jamba_sdk_cpp BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
        auto data = trtmc::Bundle::open(argv[1]).read_section("tokenizer.json");
        const auto bytes = data.bytes();
        auto tokenizer = trtmc::jamba::CreateBpeTokenizer(
            reinterpret_cast<const char*>(bytes.data()), bytes.size(), true);
        const auto oversized = std::string(256 * 1024 - 2, ' ') + u8"\u3000";
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto limit = request.at("max_new_tokens").get<std::int64_t>();
            const auto prompt = request.at("prompt").get<std::string>();
            const auto result = task.run({prompt}, {{"max_new_tokens", limit}});
            const auto ids = result.token_ids();
            const auto text = result.text();
            const auto source = tokenizer->encode(prompt);
            if (!verify_jamba_c(argv[1], argv[2], {oversized.data(), oversized.size()},
                                {prompt.data(), prompt.size()}, {source.data(), source.size()},
                                limit, {ids.data(), ids.size()}, {text.data(), text.size()}))
                throw std::runtime_error("Jamba C11 continuation or input admission failed");
            results.push_back({{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
                               {"text", std::string(text)},
                               {"source_ids", source}});
        }
        try {
            (void)task.run({std::string("overflow")}, {{"max_new_tokens", std::int64_t{1000000}}});
            throw std::runtime_error("Jamba accepted cache overflow");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_ARGUMENT)
                throw;
        }
        try {
            (void)task.run({oversized});
            throw std::runtime_error("Jamba accepted an oversized raw prefix");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_ARGUMENT)
                throw;
        }
        const auto& first = requests.at(0);
        const auto recovered =
            task.run({first.at("prompt").get<std::string>()},
                     {{"max_new_tokens", first.at("max_new_tokens").get<std::int64_t>()}});
        const auto recovered_ids = recovered.token_ids();
        if (std::vector<std::int32_t>(recovered_ids.begin(), recovered_ids.end()) !=
            results.at(0).at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("Jamba request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
