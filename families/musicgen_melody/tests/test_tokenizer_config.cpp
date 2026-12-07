/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicgen_melody/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using nlohmann::json;

auto load(const json& config) {
    const auto text = config.dump();
    return trtmc::musicgen_melody::CreateUnigramTokenizer(text.data(), text.size(), false);
}

void reject(const json& config, const char* label) {
    try {
        (void)load(config);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(std::string("unsupported tokenizer configuration was accepted: ") +
                             label);
}

int main() {
    const json base = {
        {"model",
         {{"type", "Unigram"},
          {"unk_id", 0},
          {"vocab", json::array({json::array({"<unk>", -10.0}), json::array({"▁hello", -1.0}),
                                 json::array({"▁world", -1.0}), json::array({"a", -2.0}),
                                 json::array({"▁", -3.0})})}}},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "WhitespaceSplit"}},
            {{"type", "Metaspace"},
             {"replacement", "▁"},
             {"prepend_scheme", "always"},
             {"split", true}}}}}},
        {"added_tokens",
         {{{"id", 5},
           {"content", "<special>"},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"single_word", false}}}}};

    auto tok = load(base);
    if (tok->encode(" hello\tworld<special>hello ") != std::vector<int32_t>{1, 2, 5, 1})
        throw std::runtime_error("supported tokenizer configuration changed token IDs");
    if (tok->encode("▁hello") != std::vector<int32_t>{1})
        throw std::runtime_error("existing Metaspace markers must not be duplicated");
    if (tok->decode({1, 5, 2}) != "hello<special> world")
        throw std::runtime_error("decode must preserve special/added tokens by default");

    // Malformed UTF-8 must not swallow valid following ASCII characters.
    // 0xC2 followed by 'a' (not a 0x80..0xBF continuation byte): 0xC2 becomes UNK, 'a' stays 'a'.
    const std::string malformed_prefix = std::string("\xC2") + "a";
    if (tok->encode(malformed_prefix) != std::vector<int32_t>{4, 0, 3})
        throw std::runtime_error("malformed UTF-8 lead byte swallowed valid following ASCII byte");

    // Overlong 2-byte encoding of '/' (0xC0 0xAF) and UTF-16 surrogate (0xED 0xA0 0x80) followed by
    // 'a' must emit UNK then 'a'.
    const std::string overlong_then_a = std::string("\xC0\xAF") + "a";
    if (tok->encode(overlong_then_a) != std::vector<int32_t>{4, 0, 3})
        throw std::runtime_error("overlong UTF-8 encoding was not rejected cleanly");
    const std::string surrogate_then_a = std::string("\xED\xA0\x80") + "a";
    if (tok->encode(surrogate_then_a) != std::vector<int32_t>{4, 0, 3})
        throw std::runtime_error("UTF-16 surrogate UTF-8 sequence was not rejected cleanly");

    // Bounded encoding rejects token-budget overflow and oversized byte inputs before scanning.
    if (tok->encode_bounded("hello world", 2) != std::vector<int32_t>{1, 2})
        throw std::runtime_error("encode_bounded rejected an exact-budget prompt");
    bool bounded_rejected = false;
    try {
        (void)tok->encode_bounded("hello world hello", 2);
    } catch (const std::invalid_argument&) {
        bounded_rejected = true;
    }
    if (!bounded_rejected)
        throw std::runtime_error("encode_bounded did not reject token-budget overflow");
    bounded_rejected = false;
    try {
        (void)tok->encode_bounded(std::string(100000, 'a'), 64);
    } catch (const std::invalid_argument&) {
        bounded_rejected = true;
    }
    if (!bounded_rejected)
        throw std::runtime_error("encode_bounded did not reject oversized byte input");

    // Normalizer rejections.
    for (const char* type : {"Replace", "Strip", "NFKC", "Lowercase", "Prepend", "Unknown"}) {
        auto config = base;
        config["normalizer"] = {{"type", type}};
        reject(config, type);
    }
    for (const json& normalizer :
         {json{{"type", "Sequence"}, {"normalizers", json::array()}},
          json{{"type", "Sequence"}, {"normalizers", {{{"type", "Strip"}}}}}}) {
        auto config = base;
        config["normalizer"] = normalizer;
        reject(config, "normalizer sequence");
    }

    // Pre-tokenizer rejections.
    for (const json& pretokenizer :
         {json(nullptr), json{{"type", "ByteLevel"}}, base["pre_tokenizer"]["pretokenizers"][1]}) {
        auto config = base;
        config["pre_tokenizer"] = pretokenizer;
        reject(config, "pre_tokenizer");
    }
    for (const json& option :
         {json{{"add_prefix_space", false}}, json{{"prepend_scheme", "never"}},
          json{{"prepend_scheme", "first"}}, json{{"split", false}}, json{{"replacement", "_"}}}) {
        auto config = base;
        config["pre_tokenizer"]["pretokenizers"][1].update(option);
        reject(config, "metaspace option");
    }
    {
        auto config = base;
        config["pre_tokenizer"]["pretokenizers"][0]["type"] = "Whitespace";
        reject(config, "Whitespace pretokenizer");
    }

    // Added token & schema rejections.
    for (const char* flag : {"lstrip", "rstrip", "normalized", "single_word"}) {
        auto config = base;
        config["added_tokens"][0][flag] = true;
        reject(config, flag);
    }
    {
        auto config = base;
        config["added_tokens"][0]["id"] = 7;
        reject(config, "non-contiguous added_token id leaving hole");
    }
    {
        auto config = base;
        config["added_tokens"][0]["id"] = 100000000;
        reject(config, "huge added_token id");
    }
    {
        auto config = base;
        config["added_tokens"][0]["id"] = 5.5;
        reject(config, "float added_token id");
    }
    {
        auto config = base;
        config["added_tokens"][0]["content"] = "";
        reject(config, "empty added_token content");
    }
    {
        auto config = base;
        config["added_tokens"].push_back(config["added_tokens"][0]);
        reject(config, "duplicate added_token");
    }
    {
        auto config = base;
        config["model"]["unk_id"] = 999;
        reject(config, "oob unk_id");
    }
    {
        auto config = base;
        config["model"]["unk_id"] = true;
        reject(config, "bool unk_id");
    }
    {
        auto config = base;
        config["model"]["type"] = "BPE";
        reject(config, "non-Unigram model type");
    }
    {
        auto config = base;
        config["post_processor"] = {{"type", "UnknownPostProcessor"}};
        reject(config, "unknown post_processor");
    }
    {
        auto config = base;
        config["post_processor"] = {
            {"type", "TemplateProcessing"},
            {"single", {{{"Sequence", {{"id", "A"}}}, {"SpecialToken", {{"id", "<special>"}}}}}}};
        reject(config, "multi-op TemplateProcessing item");
    }

    std::cout << "ALL PASSED\n";
    return 0;
}
