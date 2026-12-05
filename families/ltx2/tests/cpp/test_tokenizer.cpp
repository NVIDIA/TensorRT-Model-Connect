/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx2/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4)
        return 2;
    std::ifstream stream(argv[1]);
    stream.exceptions(std::ios::badbit);
    const std::string bytes((std::istreambuf_iterator<char>(stream)),
                            std::istreambuf_iterator<char>());
    const trtmc::ltx2::Tokenizer tokenizer(bytes);
    const auto input = tokenizer.encode(argv[2], argc == 4 ? std::stoul(argv[3]) : 128);
    std::cout << nlohmann::json{{"input_ids", input.ids}, {"attention_mask", input.mask}}.dump()
              << '\n';
}
