/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/t5gemma/runtime/tokenizer.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::int32_t parse_vocab_size(std::string_view text) {
    std::int32_t size{};
    const auto* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, size);
    if (result.ec != std::errc{} || result.ptr != end || size <= 0)
        throw std::invalid_argument("Invalid T5Gemma vocabulary size");
    return size;
}

std::vector<std::int32_t> parse_token_ids(const nlohmann::json& entry) {
    if (!entry.is_array())
        throw std::invalid_argument("T5Gemma consumer entry must be a string or token ID array");
    std::vector<std::int32_t> ids;
    ids.reserve(entry.size());
    constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    for (const auto& value : entry) {
        if (!value.is_number_integer())
            throw std::invalid_argument("T5Gemma consumer received an invalid token ID");
        const auto id = value.get<std::uint64_t>();
        if (id > max)
            throw std::invalid_argument("T5Gemma consumer received an invalid token ID");
        ids.push_back(static_cast<std::int32_t>(id));
    }
    return ids;
}

void self_test() {
    auto config = nlohmann::json::parse(R"({
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                          "behavior": "MergedWithPrevious", "invert": false},
        "post_processor": {"type": "TemplateProcessing",
                           "single": [{"Sequence": {"id": "A", "type_id": 0}}]},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}
        ]},
        "model": {"type": "BPE", "byte_fallback": true, "dropout": null,
                  "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "vocab": {"a": 0, "▁": 1, "aa": 2}, "merges": [["a", "a"]]}
    })");
    auto& vocab = config.at("model").at("vocab");
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (unsigned byte = 0; byte < 256; ++byte) {
        std::string token = "<0x00>";
        token[3] = hex[byte >> 4];
        token[4] = hex[byte & 0xF];
        vocab[token] = byte + 3;
    }
    const trtmc::t5gemma::Tokenizer tokenizer(config.dump(), 259);
    const auto ids = tokenizer.encode("aa a", 4);
    if (ids != std::vector<std::int32_t>{2, 1, 0} || tokenizer.decode(ids) != "aa a")
        throw std::runtime_error("T5Gemma tokenizer self-test failed");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc != 3)
            throw std::invalid_argument(
                "usage: test_t5gemma_tokenizer --self-test | TOKENIZER VOCAB_SIZE");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file)
            throw std::runtime_error("Could not open tokenizer JSON");
        const std::string config{std::istreambuf_iterator<char>(file), {}};
        const trtmc::t5gemma::Tokenizer tokenizer(config, parse_vocab_size(argv[2]));
        const auto input = nlohmann::json::parse(std::cin);
        if (!input.is_array())
            throw std::invalid_argument("T5Gemma consumer input must be a JSON array");
        auto output = nlohmann::json::array();
        for (const auto& entry : input) {
            const auto tokens = entry.is_string() ? tokenizer.encode(entry.get<std::string>(), 512)
                                                  : parse_token_ids(entry);
            output.push_back({{"ids", tokens}, {"text", tokenizer.decode(tokens)}});
        }
        std::cout << output.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
