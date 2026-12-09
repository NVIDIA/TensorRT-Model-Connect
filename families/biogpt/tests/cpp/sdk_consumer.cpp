/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int check_biogpt_c(const char*, const char*, trtmc_i32_view, const trtmc_config_view_v1*,
                              trtmc_i32_view, trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_biogpt_sdk BUNDLE RUNTIME REQUESTS");
        std::ifstream file(argv[3]);
        const auto rows = nlohmann::json::parse(file);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
        for (const auto& row : rows) {
            const auto source = row.at("source_ids").get<std::vector<std::int32_t>>();
            const auto expected = row.at("token_ids").get<std::vector<std::int32_t>>();
            const auto text = row.at("text").get<std::string>();
            const auto limit = row.at("max_new_tokens").get<std::int64_t>();
            const trtmc::Config config{{"max_new_tokens", limit}};
            auto check = [&](const trtmc::TextContinuationRequest& input) {
                const auto result = task.run(input, config);
                const auto ids = result.token_ids();
                if (!std::equal(ids.begin(), ids.end(), expected.begin(), expected.end()) ||
                    result.text() != text)
                    throw std::runtime_error("BioGPT public generation differs from the reference");
            };
            check({row.at("prompt").get<std::string>()});
            check({source});
            const auto entries = config.c_entries();
            const auto cfg = entries.view();
            if (!check_biogpt_c(argv[1], argv[2], {source.data(), source.size()}, &cfg,
                                {expected.data(), expected.size()}, {text.data(), text.size()}))
                throw std::runtime_error("BioGPT C11 result differs from the reference");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
