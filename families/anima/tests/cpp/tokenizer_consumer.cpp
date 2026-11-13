/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/anima/runtime/bpe.h"
#include "families/anima/runtime/t5.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: anima_tokenizer QWEN_JSON T5_JSON T5_MODEL INPUTS");
        std::ifstream a(argv[1]), b(argv[2]), c(argv[3], std::ios::binary), input(argv[4]);
        trtmc::anima::BpeTokenizer qwen(nlohmann::json::parse(a));
        trtmc::anima::T5Tokenizer t5(std::string((std::istreambuf_iterator<char>(c)), {}),
                                     nlohmann::json::parse(b));
        auto results =
            nlohmann::json{{"qwen", nlohmann::json::array()}, {"t5", nlohmann::json::array()}};
        for (const auto& text : nlohmann::json::parse(input)) {
            results["qwen"].push_back(qwen.encode(text));
            results["t5"].push_back(t5.encode(text));
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
