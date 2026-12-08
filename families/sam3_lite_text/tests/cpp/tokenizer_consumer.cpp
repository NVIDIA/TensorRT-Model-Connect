/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sam3_lite_text/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            return 1;
        std::ifstream f(argv[1]), input(argv[2]);
        trtmc::sam3_lite_text::Tokenizer tokenizer(nlohmann::json::parse(f));
        const auto prompts = nlohmann::json::parse(input);
        auto result = nlohmann::json::array();
        for (const auto& p : prompts)
            result.push_back(tokenizer.encode(p));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
