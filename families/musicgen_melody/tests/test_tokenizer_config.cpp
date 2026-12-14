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
    // Oversized whitespace-only prompt has 0 tokens after stripping, so it can only fail on the
    // byte-limit guard.
    bounded_rejected = false;
    try {
        (void)tok->encode_bounded(std::string(100000, ' '), 64);
    } catch (const std::invalid_argument&) {
        bounded_rejected = true;
    }
    if (!bounded_rejected)
        throw std::runtime_error("encode_bounded did not reject oversized whitespace-only input");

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
    {
        // Precompiled normalizer that expands 'x' into 200 spaces must trip the normalized output
        // byte cap on encode_bounded(..., 1) (budget = 256 bytes) when given "xx".
        std::vector<unsigned char> blob;
        const std::uint32_t trie_bytes = 256 * 4;
        auto push_u32 = [&](std::uint32_t v) {
            blob.push_back(static_cast<unsigned char>(v & 0xFFU));
            blob.push_back(static_cast<unsigned char>((v >> 8) & 0xFFU));
            blob.push_back(static_cast<unsigned char>((v >> 16) & 0xFFU));
            blob.push_back(static_cast<unsigned char>((v >> 24) & 0xFFU));
        };
        push_u32(trie_bytes);
        std::vector<std::uint32_t> units(256, 0);
        // Root offset = 0; char 'x' (0x78) maps to node 0x78 with has_leaf (0x100) and offset 1 ->
        // leaf value at node (0x78 ^ 1) = 0x79 with pool offset 0.
        units[0x78] = (1U << 10) | 0x100U | static_cast<std::uint32_t>('x');
        units[0x79] = 0U;
        for (auto u : units)
            push_u32(u);
        for (int i = 0; i < 200; ++i)
            blob.push_back(static_cast<unsigned char>(' '));
        blob.push_back(0);
        const char* b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string encoded;
        for (std::size_t i = 0; i < blob.size(); i += 3) {
            std::uint32_t v = static_cast<std::uint32_t>(blob[i]) << 16;
            if (i + 1 < blob.size())
                v |= static_cast<std::uint32_t>(blob[i + 1]) << 8;
            if (i + 2 < blob.size())
                v |= static_cast<std::uint32_t>(blob[i + 2]);
            encoded.push_back(b64[(v >> 18) & 0x3FU]);
            encoded.push_back(b64[(v >> 12) & 0x3FU]);
            encoded.push_back(i + 1 < blob.size() ? b64[(v >> 6) & 0x3FU] : '=');
            encoded.push_back(i + 2 < blob.size() ? b64[v & 0x3FU] : '=');
        }
        auto config = base;
        config["normalizer"] = {{"type", "Precompiled"}, {"precompiled_charsmap", encoded}};
        auto expanding_tok = load(config);
        bool expansion_rejected = false;
        try {
            (void)expanding_tok->encode_bounded("xx", 1);
        } catch (const std::invalid_argument&) {
            expansion_rejected = true;
        }
        if (!expansion_rejected)
            throw std::runtime_error("excessive Precompiled normalizer expansion was not rejected");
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
        // base vocab has 5 entries (0..4); added_tokens has 1 entry, so id=6 passes range check
        // (max_allowed = 6) and must fail specifically on contiguity.
        config["added_tokens"][0]["id"] = 6;
        bool caught = false;
        try {
            (void)load(config);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("non-contiguous") == std::string::npos)
                throw std::runtime_error(std::string("wrong error for hole: ") + e.what());
            caught = true;
        }
        if (!caught)
            throw std::runtime_error("non-contiguous added_token id=6 was accepted");
    }
    {
        // Embedded NUL byte and duplicate JSON object keys must be rejected.
        std::string with_nul = base.dump();
        with_nul.push_back('\0');
        with_nul.append("trailing");
        bool rejected_nul = false;
        try {
            (void)trtmc::musicgen_melody::CreateUnigramTokenizer(with_nul.data(), with_nul.size(),
                                                                 false);
        } catch (const std::runtime_error&) {
            rejected_nul = true;
        }
        if (!rejected_nul)
            throw std::runtime_error("embedded NUL byte in tokenizer JSON was accepted");

        const std::string dup_json = "{\"model\":{\"type\":\"Unigram\",\"type\":\"Unigram\"}}";
        bool rejected_dup = false;
        try {
            (void)trtmc::musicgen_melody::CreateUnigramTokenizer(dup_json.data(), dup_json.size(),
                                                                 false);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("duplicate") == std::string::npos)
                throw std::runtime_error(std::string("wrong error for duplicate key: ") + e.what());
            rejected_dup = true;
        }
        if (!rejected_dup)
            throw std::runtime_error("duplicate JSON key in tokenizer was accepted");
    }
    {
        // TemplateProcessing special_tokens mapping must be honored (reject mismatched/multi IDs).
        auto config = base;
        config["post_processor"] = {
            {"type", "TemplateProcessing"},
            {"single", {{{"Sequence", {{"id", "A"}}}}, {{"SpecialToken", {{"id", "eos_alias"}}}}}},
            {"special_tokens", {{"eos_alias", {{"id", "eos_alias"}, {"ids", {5}}}}}}};
        const auto text = config.dump();
        auto mapped =
            trtmc::musicgen_melody::CreateUnigramTokenizer(text.data(), text.size(), true);
        if (mapped->encode("hello") != std::vector<int32_t>{1, 5})
            throw std::runtime_error("TemplateProcessing special_tokens mapping was ignored");

        auto bad_multi = config;
        bad_multi["post_processor"]["special_tokens"]["eos_alias"]["ids"] = {5, 1};
        reject(bad_multi, "multi-ID special_tokens entry");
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
    {
        auto config = base;
        config["post_processor"] = {{"type", "TemplateProcessing"},
                                    {"single",
                                     {{{"Sequence", {{"id", "A"}}}},
                                      {{"SpecialToken", {{"id", "<special>"}}}},
                                      {{"SpecialToken", {{"id", "<special>"}}}}}}};
        reject(config, "duplicate trailing SpecialToken");
    }
    {
        auto config = base;
        config["post_processor"] = {{"type", "TemplateProcessing"},
                                    {"single",
                                     {{{"SpecialToken", {{"id", "<special>"}}}},
                                      {{"SpecialToken", {{"id", "<special>"}}}},
                                      {{"Sequence", {{"id", "A"}}}}}}};
        reject(config, "duplicate leading SpecialToken");
    }
    {
        auto config = base;
        config["post_processor"] = {
            {"type", "TemplateProcessing"},
            {"single", {{{"Sequence", {{"id", "A"}}}}, {{"Sequence", {{"id", "B"}}}}}}};
        reject(config, "two Sequence items in single template");
    }
    {
        auto config = base;
        config["post_processor"] = {{"type", "TemplateProcessing"},
                                    {"single", {{{"SpecialToken", {{"id", "<special>"}}}}}}};
        reject(config, "missing Sequence in single template");
    }

    std::cout << "ALL PASSED\n";
    return 0;
}
