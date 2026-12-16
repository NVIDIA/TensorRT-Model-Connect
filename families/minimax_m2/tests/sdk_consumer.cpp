/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <iomanip>
#include <iostream>
#include <trtmc/core.hpp>

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        std::vector<trtmc::TextContinuationResult> results;
        {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            auto task = model.task<trtmc::TextContinuation>();
            trtmc::Config config{{"max_new_tokens", int64_t{1}}};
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
