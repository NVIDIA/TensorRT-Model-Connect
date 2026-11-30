/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/owlvit/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    std::ifstream file(argv[1]);
    const std::string data((std::istreambuf_iterator<char>(file)), {});
    const auto tokenizer = trtmc::CreateBpeTokenizer(data.data(), data.size(), false);
    nlohmann::json input;
    std::cin >> input;
    auto output = nlohmann::json::array();
    for (const auto& text : input)
        output.push_back(tokenizer->encode(text.get<std::string>()));
    std::cout << output.dump() << '\n';
}
