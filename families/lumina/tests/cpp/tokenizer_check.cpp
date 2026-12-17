/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/tokenizer.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 4)
        throw std::invalid_argument("usage: test_lumina_tokenizer TOKENIZER_ASSET MAX_LENGTH MODE");
    const std::string_view mode(argv[3]);
    if (mode != "positive" && mode != "negative")
        throw std::invalid_argument("invalid tokenizer test mode");
    const std::string_view count(argv[2]);
    std::size_t limit{};
    const auto result = std::from_chars(count.data(), count.data() + count.size(), limit);
    if (result.ec != std::errc{} || result.ptr != count.data() + count.size() || limit < 2 ||
        limit > 256)
        throw std::invalid_argument("invalid tokenizer test max length");
    std::ifstream stream(argv[1], std::ios::binary);
    if (!stream)
        throw std::invalid_argument("cannot open Lumina tokenizer asset");
    const std::string bytes((std::istreambuf_iterator<char>(stream)), {});
    trtmc::lumina::LuminaBpeTokenizer tokenizer(trtmc::lumina::parse_tokenizer_asset(bytes));
    for (std::string line; std::getline(std::cin, line);) {
        const auto text = mode == "positive" ? trtmc::lumina::normalize_caption(line) : line;
        for (auto token : tokenizer.encode_prompt(text, limit))
            std::cout << token << ' ';
        std::cout << '\n';
    }
}
