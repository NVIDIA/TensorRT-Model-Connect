/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m3/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 3 && argc != 4)
        return 2;
    try {
        const auto max_tokens =
            argc == 4 ? std::stoul(argv[3]) : std::numeric_limits<std::size_t>::max();
        std::ifstream input(argv[1], std::ios::binary);
        std::string raw((std::istreambuf_iterator<char>(input)), {});
        auto tokenizer = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), false);
        std::ifstream requests(argv[2]);
        nlohmann::json samples;
        requests >> samples;
        nlohmann::json result = nlohmann::json::array();
        for (const auto& sample : samples) {
            auto ids = sample.is_array()
                           ? sample.get<std::vector<int32_t>>()
                           : tokenizer->encode(sample.get_ref<const std::string&>(), max_tokens);
            result.push_back({{"ids", ids}, {"decoded", tokenizer->decode(ids)}});
        }
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
