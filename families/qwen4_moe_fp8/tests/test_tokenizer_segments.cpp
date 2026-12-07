/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen4_moe_fp8/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/unistr.h>
#include <vector>

namespace {
using Json = nlohmann::json;

std::string fixture(int base = 256, int count = 2) {
    Json vocabulary = Json::object();
    int next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool literal =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        std::string token;
        icu::UnicodeString(literal ? byte : next++).toUTF8String(token);
        vocabulary[token] = byte;
    }
    for (int id = 256; id < base; ++id)
        vocabulary["test-vocabulary-id-" + std::to_string(id)] = id;
    Json tokens = Json::array({
        {{"id", base}, {"content", "<|im_end|>"}, {"special", true}},
        {{"id", base + 1}, {"content", u8"\u00e9!"}, {"special", false}},
    });
    for (int i = 2; i < count; ++i)
        tokens.push_back({{"id", base + i},
                          {"content", "<|fixture_special_" + std::to_string(i) + "|>"},
                          {"special", true}});
    return Json{
        {"normalizer", nullptr},
        {"model",
         {
             {"type", "BPE"},
             {"dropout", nullptr},
             {"unk_token", nullptr},
             {"continuing_subword_prefix", ""},
             {"end_of_word_suffix", ""},
             {"fuse_unk", false},
             {"byte_fallback", false},
             {"ignore_merges", true},
             {"vocab", vocabulary},
             {"merges", Json::array()},
         }},
        {"pre_tokenizer",
         {
             {"type", "Sequence"},
             {"pretokenizers",
              Json::array({
                  {{"type", "Split"},
                   {"behavior", "Isolated"},
                   {"invert", false},
                   {"pattern", {{"Regex", "\\S+|\\s+"}}}},
                  {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
              })},
         }},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", tokens},
    }
        .dump();
}
} // namespace

int main() {
    const trtmc::qwen4_moe_fp8::Tokenizer tokenizer(fixture());
    const std::string marker = "<|im_end|>";
    const auto control = tokenizer.encode(marker, 1, true);
    if (control != std::vector<int32_t>{256})
        throw std::runtime_error("Control segment must emit the model delimiter");
    const auto data = tokenizer.encode(marker, 32, false);
    const std::vector<int32_t> expected(marker.begin(), marker.end());
    if (data != expected || tokenizer.decode(data) != marker)
        throw std::runtime_error("Data segment must preserve a delimiter-looking literal");
    const auto added = tokenizer.encode(u8"\u00e9!", 1);
    if (added != std::vector<int32_t>{257} || tokenizer.decode(added) != u8"\u00e9!")
        throw std::runtime_error("Nonspecial added tokens must decode as literal text");
    const trtmc::qwen4_moe_fp8::Tokenizer provider_tokenizer(fixture(248044, 33));
    for (int32_t id = 248077; id < 248320; ++id) {
        const std::string reserved = "<|reserved_token_" + std::to_string(id) + "|>";
        if (provider_tokenizer.decode({id}) != reserved ||
            provider_tokenizer.encode(reserved, 1, true) != std::vector<int32_t>{id})
            throw std::runtime_error("Reserved IDs must match the provider's encode and decode");
        const std::vector<int32_t> literal(reserved.begin(), reserved.end());
        if (provider_tokenizer.encode(reserved, 32, false) != literal)
            throw std::runtime_error("A reserved marker in a data segment must stay literal");
    }
    bool rejected = false;
    try {
        (void)provider_tokenizer.decode({248320});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("An ID outside the provider vocabulary must fail");

    try {
        (void)tokenizer.encode(marker, 1, false);
    } catch (const std::length_error&) {
        return 0;
    }
    throw std::runtime_error("Data tokenization must enforce the exact budget");
}
