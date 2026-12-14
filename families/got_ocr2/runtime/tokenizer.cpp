/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/got_ocr2/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_map>

namespace trtmc::got_ocr2 {
namespace {

std::unordered_map<std::uint32_t, unsigned char> byte_decoder() {
    std::unordered_map<std::uint32_t, unsigned char> result;
    std::uint32_t extra = 256;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        result.emplace(direct ? byte : extra++, static_cast<unsigned char>(byte));
    }
    return result;
}

bool continuation(unsigned char byte) {
    return (byte & 192) == 128;
}

int valid_prefix(std::string_view bytes, std::size_t position) {
    const auto first = static_cast<unsigned char>(bytes[position]);
    if (first < 128)
        return 1;
    const auto length = first >= 194 && first <= 223   ? 2
                        : first >= 224 && first <= 239 ? 3
                        : first >= 240 && first <= 244 ? 4
                                                       : 0;
    if (!length)
        return -1;
    for (int i = 1; i < length; ++i) {
        if (position + i >= bytes.size())
            return -static_cast<int>(bytes.size() - position);
        const auto byte = static_cast<unsigned char>(bytes[position + i]);
        if (!continuation(byte) || (i == 1 && first == 224 && byte < 160) ||
            (i == 1 && first == 237 && byte >= 160) || (i == 1 && first == 240 && byte < 144) ||
            (i == 1 && first == 244 && byte >= 144))
            return -i;
    }
    return length;
}

std::uint32_t read_codepoint(std::string_view text, std::size_t& position) {
    const auto first = static_cast<unsigned char>(text[position++]);
    if (first < 128)
        return first;
    if (const auto length = valid_prefix(text, position - 1); length < 0)
        throw std::runtime_error("GOT-OCR 2.0 tokenizer contains malformed UTF-8");
    const int continuation = first < 224 ? 1 : first < 240 ? 2 : 3;
    std::uint32_t value = first & ((1U << (6 - continuation)) - 1);
    for (int i = 0; i < continuation; ++i) {
        if (position >= text.size() || (static_cast<unsigned char>(text[position]) & 192) != 128)
            throw std::runtime_error("GOT-OCR 2.0 tokenizer contains malformed UTF-8");
        value = (value << 6) | (static_cast<unsigned char>(text[position++]) & 63);
    }
    return value;
}

std::string token_bytes(std::string_view text,
                        const std::unordered_map<std::uint32_t, unsigned char>& decoder,
                        bool allow_literal = false) {
    std::string result;
    for (std::size_t position = 0; position < text.size();) {
        const auto found = decoder.find(read_codepoint(text, position));
        if (found == decoder.end()) {
            if (allow_literal)
                return std::string(text);
            throw std::runtime_error("GOT-OCR 2.0 requires the checkpoint ByteLevel vocabulary");
        }
        result.push_back(static_cast<char>(found->second));
    }
    return result;
}

// Match the ByteLevel decoder's replacement policy for a truncated UTF-8 tail.
std::string replace_invalid_utf8(std::string_view bytes) {
    std::string result;
    for (std::size_t position = 0; position < bytes.size();) {
        const auto length = valid_prefix(bytes, position);
        if (length < 0) {
            result += "\xef\xbf\xbd";
            position += static_cast<std::size_t>(-length);
        } else {
            result.append(bytes.substr(position, static_cast<std::size_t>(length)));
            position += static_cast<std::size_t>(length);
        }
    }
    return result;
}

} // namespace

Tokenizer::Tokenizer(std::string_view document, std::int32_t vocab_size) {
    if (vocab_size <= 0)
        throw std::invalid_argument("GOT-OCR 2.0 vocabulary size must be positive");
    const auto json = nlohmann::json::parse(document);
    const auto& vocab = json.at("model").at("vocab");
    const auto& added = json.at("added_tokens");
    if (json.at("model").at("type") != "BPE" || json.at("decoder").at("type") != "ByteLevel" ||
        !vocab.is_object() || !added.is_array() ||
        vocab.size() + added.size() != static_cast<std::size_t>(vocab_size))
        throw std::runtime_error("GOT-OCR 2.0 requires its complete BPE ByteLevel vocabulary");
    bytes_.resize(static_cast<std::size_t>(vocab_size));
    special_.resize(bytes_.size(), false);
    const auto decoder = byte_decoder();
    const auto read_id = [&](const nlohmann::json& value, std::size_t minimum,
                             std::size_t maximum) {
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() < minimum ||
            value.get<std::uint64_t>() >= maximum)
            throw std::runtime_error("GOT-OCR 2.0 tokenizer vocabulary ID is out of range");
        auto id = value.get<std::size_t>();
        if (!bytes_[id].empty())
            throw std::runtime_error("GOT-OCR 2.0 tokenizer vocabulary repeats an ID");
        return id;
    };
    for (const auto& item : vocab.items()) {
        const auto id = read_id(item.value(), 0, vocab.size());
        if (item.key().empty())
            throw std::runtime_error("GOT-OCR 2.0 tokenizer vocabulary contains an empty token");
        bytes_[id] = token_bytes(item.key(), decoder);
    }
    for (const auto& item : added) {
        const auto id = read_id(item.at("id"), vocab.size(), bytes_.size());
        auto content = item.at("content").get<std::string>();
        if (content.empty() || !item.at("special").is_boolean())
            throw std::runtime_error("GOT-OCR family tokenizer has an invalid added token");
        special_[id] = item.at("special").get<bool>();
        bytes_[id] = special_[id] ? std::move(content) : token_bytes(content, decoder, true);
    }
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string bytes;
    for (const auto id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= bytes_.size())
            throw std::invalid_argument("GOT-OCR 2.0 generated token ID is out of range");
        if (!special_[id])
            bytes += bytes_[id];
    }
    return replace_invalid_utf8(bytes);
}

} // namespace trtmc::got_ocr2
