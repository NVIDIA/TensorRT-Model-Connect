/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dia/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: dia_tokenizer INPUTS");
        std::ifstream input(argv[1]);
        const auto requests = nlohmann::json::parse(input);
        auto results = nlohmann::json::array();
        for (const auto& text : requests)
            results.push_back(trtmc::dia::tokenize(text));
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
