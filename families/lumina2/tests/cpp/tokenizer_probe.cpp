/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina2/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    std::ifstream stream(argv[1]);
    std::string data{std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
    trtmc::lumina2::Tokenizer tokenizer(data);
    bool malformed_rejected = false;
    try {
        (void)tokenizer.encode("\xF4\x90\x80\x80", 256);
    } catch (const std::invalid_argument&) {
        malformed_rejected = true;
    }
    if (!malformed_rejected)
        throw std::runtime_error("out-of-range UTF-8 code point was accepted");
    const auto probes = nlohmann::json::parse(std::cin);
    for (const auto& probe : probes) {
        const auto result =
            tokenizer.encode(probe.at("text").get<std::string>(), probe.at("limit").get<int>());
        std::cout << nlohmann::json{{"length", result.length}, {"ids", result.ids}}.dump() << '\n';
    }
}
