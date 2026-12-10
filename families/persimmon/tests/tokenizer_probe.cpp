/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/persimmon/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {

bool rejects_incomplete_model(const std::string& model) {
    try {
        const trtmc::persimmon::Tokenizer tokenizer(model, 4, 1);
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find("serialization") != std::string_view::npos;
    }
    return false;
}

int self_test() {
    // A small Unigram model with UNKNOWN, USER_DEFINED and normal pieces.
    using namespace std::string_literals;
    const auto model = "\x0a\x09\x0a\x05<unk>\x18\x02"s + "\x0a\x0f\x0a\x0b|ENDOFTEXT|\x18\x04"s +
                       "\x0a\x05\x0a\x03\xe2\x96\x81"s +
                       "\x0a\x03\x0a\x01"
                       "a"s;
    const trtmc::persimmon::Tokenizer tokenizer(model, 4, 1);
    const std::vector<int32_t> expected{1, 0, 1, 2, 3};
    if (tokenizer.encode("<unk>|ENDOFTEXT|a", 16) != expected || tokenizer.decode(expected) != "a")
        return 1;

    // A truncated field and a scalar in place of a normalizer message.
    return rejects_incomplete_model(model + "\x80"s) &&
                   rejects_incomplete_model(model + "\x18\x00"s)
               ? 0
               : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--self-test")
        return self_test();
    if (argc != 2 && argc != 4)
        return 2;
    try {
        std::ifstream source(argv[1], std::ios::binary);
        if (!source)
            throw std::runtime_error("Could not read the Persimmon tokenizer model");
        const std::string serialized{std::istreambuf_iterator<char>(source), {}};
        const int vocab = argc == 4 ? std::stoi(argv[2]) : 262144;
        const int bos = argc == 4 ? std::stoi(argv[3]) : 71013;
        const trtmc::persimmon::Tokenizer tokenizer(serialized, vocab, bos);
        for (std::string line; std::getline(std::cin, line);) {
            const auto request = nlohmann::json::parse(line);
            nlohmann::json response;
            for (const auto& value : request) {
                if (value.is_string())
                    response.push_back(tokenizer.encode(value.get<std::string>(), 1024));
                else
                    response.push_back(tokenizer.decode(value.get<std::vector<int32_t>>()));
            }
            std::cout << response.dump() << '\n';
        }
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
