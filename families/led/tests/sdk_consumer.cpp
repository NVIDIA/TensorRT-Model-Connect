/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/led/runtime/tokenizer.h"
#include "trtmc/trtmc.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

// Independently load and invoke the model through the C11 interface using token IDs.
extern "C" int verify_led_c(const char* bundle, const char* runtime, trtmc_i32_view prefix,
                            std::int64_t limit, trtmc_i32_view expected_ids,
                            trtmc_string_view expected_text);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_led_sdk_cpp BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto task = trtmc::Model::load(argv[1], options).task<trtmc::ConditionalTextGeneration>();
        auto bundle = trtmc::Bundle::open(argv[1]);
        const auto runtime_section = bundle.read_section("runtime.json");
        const auto runtime_bytes = runtime_section.bytes();
        const auto runtime = nlohmann::json::parse(runtime_bytes.begin(), runtime_bytes.end());
        const auto fields = task.config_fields();
        const auto budget = std::find_if(fields.begin(), fields.end(), [](const auto& field) {
            return field.name == "max_new_tokens";
        });
        if (budget == fields.end() || !budget->default_value ||
            budget->default_value->get<std::int64_t>() !=
                std::min(16, runtime.at("max_decode_length").get<int>()))
            throw std::runtime_error("LED SDK default disagrees with the decoder profile");
        auto data = bundle.read_section("tokenizer.json");
        const auto bytes = data.bytes();
        auto tokenizer = trtmc::led::CreateBpeTokenizer(reinterpret_cast<const char*>(bytes.data()),
                                                        bytes.size(), true);
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto limit = request.at("max_new_tokens").get<std::int64_t>();
            const auto prompt = request.at("prompt").get<std::string>();
            const auto result = task.run({prompt}, {{"max_new_tokens", limit}});
            const auto ids = result.token_ids();
            const auto text = result.text();
            const auto source = tokenizer->encode(prompt);
            if (!verify_led_c(argv[1], argv[2], {source.data(), source.size()}, limit,
                              {ids.data(), ids.size()}, {text.data(), text.size()}))
                throw std::runtime_error("LED C token-input result disagrees with C++ raw text");
            results.push_back({{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
                               {"text", std::string(text)},
                               {"source_ids", source}});
        }
        try {
            (void)task.run({std::string("overflow")}, {{"max_new_tokens", std::int64_t{1000000}}});
            throw std::runtime_error("LED accepted cache overflow");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        try {
            const auto source_length = runtime.at("max_source_length").get<std::size_t>();
            // The checkpoint's <mask> consumes leading whitespace during tokenization.
            (void)task.run({std::string(128 * source_length, ' ') + "<mask>"});
            throw std::runtime_error("LED accepted an oversized raw source");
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
            throw std::runtime_error("LED request state leaked after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
