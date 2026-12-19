/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/text.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_m2m_100_sdk_cpp BUNDLE RUNTIME_ROOT FIXTURE");
        std::ifstream file(argv[3]);
        const auto sample = nlohmann::json::parse(file);
        const trtmc::Config controls{{"max_new_tokens", sample.at("limit").get<int64_t>()}};
        const auto result = [&] {
            trtmc::LoadOptions load;
            load.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], load);
            auto task = model.task<trtmc::TextTranslation>();
            const auto prompt = sample.at("prompt").get<std::string>();
            try {
                (void)task.run({prompt, std::string("unknown-language"), std::nullopt}, controls);
                throw std::runtime_error("accepted an unknown target language");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_ARGUMENT)
                    throw;
            }
            auto generate = model.task<trtmc::ConditionalTextGeneration>();
            for (const auto size : {0, 129}) {
                const std::vector<int32_t> invalid(size, 2);
                try {
                    (void)generate.run({invalid}, controls);
                    throw std::runtime_error("accepted an incomplete or oversized frame");
                } catch (const trtmc::Error& error) {
                    if (error.code() != TRTMC_INVALID_ARGUMENT)
                        throw;
                }
            }
            const auto source_ids = sample.at("source_ids").get<std::vector<int32_t>>();
            const auto expected = sample.at("ids").get<std::vector<int32_t>>();
            auto framed = controls;
            framed.add("forced_bos_token_id", static_cast<int64_t>(expected.at(0)));
            const auto prepared = generate.run({source_ids}, framed);
            const auto ids = prepared.token_ids();
            if (std::vector<int32_t>(ids.begin(), ids.end()) != expected ||
                prepared.text() != sample.at("text").get<std::string>())
                throw std::runtime_error("C++ framed translation differs from the CLI");
            return task.run({prompt, sample.at("target").get<std::string>(),
                             sample.at("source").get<std::string>()},
                            controls);
        }();
        const auto ids = result.token_ids();
        if (std::vector<int32_t>(ids.begin(), ids.end()) !=
                sample.at("ids").get<std::vector<int32_t>>() ||
            result.text() != sample.at("text").get<std::string>())
            throw std::runtime_error(
                "C++ named-language translation differs from the numerical-ID CLI");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
