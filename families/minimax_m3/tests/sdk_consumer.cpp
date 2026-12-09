/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <iomanip>
#include <iostream>
#include <string>
#include <trtmc/core.hpp>

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5)
        return 2;
    try {
        std::vector<trtmc::TextContinuationResult> results;
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto task = model.task<trtmc::TextContinuation>();
            trtmc::Config config;
            if (argc == 5) {
                std::size_t parsed = 0;
                const auto count = std::stoll(argv[4], &parsed);
                if (argv[4][parsed] != '\0' || count < 1 || count > 128)
                    return 2;
                config = {{"max_new_tokens", static_cast<int64_t>(count)}};
            }
            for (int i = 0; i < 2; ++i)
                results.push_back(task.run({std::string(argv[3])}, config));
        }
        for (const auto& result : results) {
            std::cout << "{\"text_hex\":\"";
            for (unsigned char c : result.text())
                std::cout << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c);
            std::cout << std::dec << "\",\"token_ids\":[";
            for (std::size_t i = 0; i < result.token_ids().size(); ++i)
                std::cout << (i ? "," : "") << result.token_ids()[i];
            std::cout << "]}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
