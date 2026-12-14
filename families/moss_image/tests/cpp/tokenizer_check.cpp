/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/tokenizer.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 3)
        throw std::invalid_argument("usage: test_moss_image_tokenizer TOKENIZER_JSON MAX_LENGTH");
    const std::string_view count(argv[2]);
    std::size_t limit{};
    const auto parsed = std::from_chars(count.data(), count.data() + count.size(), limit);
    if (parsed.ec != std::errc{} || parsed.ptr != count.data() + count.size() || limit < 1 ||
        limit > 4096)
        throw std::invalid_argument("invalid tokenizer test max length");
    std::ifstream stream(argv[1], std::ios::binary);
    if (!stream)
        throw std::invalid_argument("cannot open MOSS-Image tokenizer.json");
    const std::string json_bytes((std::istreambuf_iterator<char>(stream)), {});
    trtmc::moss_image::Qwen3BpeTokenizer tokenizer(json_bytes, 248320);
    for (std::string line; std::getline(std::cin, line);) {
        for (const int32_t token : tokenizer.encode_chat_prompt(line, limit))
            std::cout << token << ' ';
        std::cout << '\n';
    }
}
