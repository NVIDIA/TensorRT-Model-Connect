/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ace_step_1_5/runtime/tokenizer.h"

#include "families/ace_step_1_5/runtime/sampling.h"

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
    const bool dump_contract = argc == 4 && std::string_view(argv[3]) == "--contract";
    if (argc != 3 && !dump_contract)
        return 1;
    auto tokenizer_json = read(argv[1]);
    auto prompt = read(argv[2]);
    const auto tokenizer = trtmc::ace_step_1_5::CreateBpeTokenizer(tokenizer_json.data(),
                                                                   tokenizer_json.size(), 151669);
    const auto eos = tokenizer->id_for_token("<|endoftext|>");
    const auto inputs = trtmc::ace_step_1_5::prepare_caption_inputs(*tokenizer, prompt, eos);
    if (!dump_contract) {
        for (std::size_t i = 0; i < inputs.prompt_length; ++i)
            std::cout << inputs.prompt_ids[i] << '\n';
        return 0;
    }
    std::cout << "{\"prompt_length\":" << inputs.prompt_length << ",\"prompt_ids\":[";
    for (std::size_t i = 0; i < inputs.prompt_ids.size(); ++i)
        std::cout << (i ? "," : "") << inputs.prompt_ids[i];
    std::cout << "],\"condition_mask\":[";
    for (std::size_t i = 0; i < inputs.condition_mask.size(); ++i) {
        const float value = inputs.condition_mask[i];
        int encoded = 0;
        if (value == 0.0F)
            encoded = 0;
        else if (value == -1e30F)
            encoded = -1;
        else
            throw std::runtime_error("unexpected ACE-Step 1.5 condition_mask value");
        std::cout << (i ? "," : "") << encoded;
    }
    std::cout << "]}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
