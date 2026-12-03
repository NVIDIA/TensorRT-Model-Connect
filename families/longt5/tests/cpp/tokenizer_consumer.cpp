/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longt5/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        const std::ifstream::openmode mode = std::ios::in | std::ios::binary;
        std::ifstream file(argv[1], mode);
        if (!file)
            throw std::runtime_error("LongT5 fixture tokenizer is missing");
        const std::string json(std::istreambuf_iterator<char>{file}, {});
        const trtmc::longt5::Tokenizer tokenizer(json);
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto task = nlohmann::json::parse(line);
            try {
                const auto ids =
                    tokenizer.encode(task.at("text").get<std::string>(), task.value("limit", 4096));
                const nlohmann::json result{
                    {"ids", ids},
                    {"text", tokenizer.decode(ids)},
                };
                std::cout << result.dump() << '\n';
            } catch (const std::invalid_argument& error) {
                std::cout << nlohmann::json{{"error", error.what()}}.dump() << '\n';
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
