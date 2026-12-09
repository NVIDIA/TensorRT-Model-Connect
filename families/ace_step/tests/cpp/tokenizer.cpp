/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step/runtime/tokenizer.h"

#include "families/ace_step/runtime/sampling.h"

#include <fstream>
#include <iostream>
#include <iterator>

std::string read(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("cannot open tokenizer test input");
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) try {
    if (argc != 3)
        return 1;
    auto tokenizer_json = read(argv[1]);
    auto prompt = read(argv[2]);
    if (!prompt.empty() && prompt.back() == '\n')
        prompt.pop_back();
    const auto tokenizer =
        trtmc::ace_step::CreateBpeTokenizer(tokenizer_json.data(), tokenizer_json.size(), 151669);
    auto ids = tokenizer->encode(trtmc::ace_step::format_caption(prompt), 255);
    ids.push_back(tokenizer->id_for_token("<|endoftext|>"));
    for (int32_t id : ids)
        std::cout << id << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
