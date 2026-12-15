/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/tokenizer.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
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
    constexpr std::size_t kMaxTokenizerBytes = 64U * 1024U * 1024U;
    std::string json_bytes;
    char buf[8192];
    while (stream.read(buf, sizeof(buf)) || stream.gcount() > 0) {
        const auto got = static_cast<std::size_t>(stream.gcount());
        if (json_bytes.size() + got > kMaxTokenizerBytes)
            throw std::invalid_argument("tokenizer.json exceeds 64 MiB limit");
        json_bytes.append(buf, got);
    }
    if (json_bytes.find('\0') != std::string::npos)
        throw std::invalid_argument("tokenizer.json contains raw NUL byte");
    trtmc::moss_image::Qwen3BpeTokenizer tokenizer(json_bytes, 248320);
    constexpr std::size_t kMaxStdinBytes = 16U * 1024U * 1024U;
    constexpr std::size_t kMaxPrompts = 1024U;
    std::string payload;
    while (std::cin.read(buf, sizeof(buf)) || std::cin.gcount() > 0) {
        const auto got = static_cast<std::size_t>(std::cin.gcount());
        if (payload.size() + got > kMaxStdinBytes)
            throw std::invalid_argument("stdin payload exceeds 16 MiB limit");
        payload.append(buf, got);
    }
    if (payload.find('\0') != std::string::npos)
        throw std::invalid_argument("stdin payload contains raw NUL byte");
    const auto prompts = nlohmann::json::parse(payload);
    if (!prompts.is_array() || prompts.size() > kMaxPrompts)
        throw std::invalid_argument("stdin must be a JSON array of at most 1024 prompt strings");
    nlohmann::json encoded = nlohmann::json::array();
    for (const auto& item : prompts) {
        if (!item.is_string())
            throw std::invalid_argument("each prompt entry must be a JSON string");
        encoded.push_back(tokenizer.encode_chat_prompt(item.get<std::string>(), limit));
    }
    std::cout << encoded.dump() << '\n';
}
