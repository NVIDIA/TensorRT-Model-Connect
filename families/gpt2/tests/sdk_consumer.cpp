/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_expected.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    if (argc != 8)
        return 2;
    try {
        trtmc::LoadOptions opts;
        opts.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], opts);
        auto task = model.task<trtmc::TextContinuation>();
        try {
            (void)task.run({std::string{}}, {});
            throw std::runtime_error("GPT-2 accepted an empty prefix");
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_ARGUMENT)
                throw;
        }
        const trtmc::Config config{
            {"max_new_tokens", static_cast<std::int64_t>(std::stoll(argv[4]))}};
        std::ifstream prefix_file(argv[7]);
        std::vector<std::int32_t> prefix_ids;
        for (std::int32_t id; prefix_file >> id;)
            prefix_ids.push_back(id);
        if (!prefix_file.eof() || prefix_ids.empty())
            throw std::runtime_error("invalid GPT-2 tokenizer fixture");
        for (const auto& prefix : {trtmc::TextContinuationRequest{std::string{argv[3]}},
                                   trtmc::TextContinuationRequest{prefix_ids}}) {
            auto result = task.run(prefix, config);
            const auto ids = result.token_ids();
            const auto text = result.text();
            if (!gpt2_matches_file(argv[5], ids.data(), ids.size() * sizeof(std::int32_t)) ||
                !gpt2_matches_file(argv[6], text.data(), text.size()))
                throw std::runtime_error(
                    "GPT-2 C++ tokens or text differ from the validated CLI output");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
