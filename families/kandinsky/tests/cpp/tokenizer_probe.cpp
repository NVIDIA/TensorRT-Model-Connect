/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace k = trtmc::kandinsky;

namespace {
std::string load(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("tokenizer file is missing");
    return {std::istreambuf_iterator<char>(stream), {}};
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    const k::ClipTokenizer prior(load(argv[1]));
    const auto decoder_json = load(argv[2]);
    const auto decoder = k::CreateUnigramTokenizer(decoder_json.data(), decoder_json.size(), false);
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto prompt = nlohmann::json::parse(line).get<std::string>();
        const auto clip = prior.encode(prompt);
        const auto xlm = k::encode_decoder_tokens(*decoder, prompt, 77);
        std::cout << nlohmann::json{{"prior_ids", clip.ids},
                                    {"prior_length", clip.length},
                                    {"prior_eos", clip.eos_index},
                                    {"decoder_ids", xlm.ids},
                                    {"decoder_keep", xlm.keep},
                                    {"decoder_positions", xlm.positions}}
                         .dump()
                  << '\n';
    }
}
