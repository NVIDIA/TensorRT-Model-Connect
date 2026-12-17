/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-only checks of the Audio Flamingo 3 tokenizer's NFC normalizer and Split
// pattern. The fixture is a byte-level BPE with one token per byte (id = byte
// value) plus three merges, with the checkpoint's normalizer and pre-tokenizer.
// A merge shows whether two bytes ended up in one pre-token. Expected ids were
// produced by Hugging Face `tokenizers` from the same fixture.

#include "families/audioflamingo3/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// The checkpoint's Split pattern (tokenizer.json pre_tokenizer.pretokenizers[0]).
constexpr const char* kSplitPattern =
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

std::string utf8(uint32_t code_point) {
    std::string out;
    if (code_point < 0x80) {
        out += static_cast<char>(code_point);
    } else if (code_point < 0x800) {
        out += static_cast<char>(0xc0 | (code_point >> 6));
        out += static_cast<char>(0x80 | (code_point & 0x3f));
    } else {
        out += static_cast<char>(0xe0 | (code_point >> 12));
        out += static_cast<char>(0x80 | ((code_point >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (code_point & 0x3f));
    }
    return out;
}

// GPT-2 byte-to-character table of byte-level BPE vocabularies.
std::vector<std::string> byte_symbols() {
    std::vector<std::string> symbols(256);
    uint32_t extra = 0;
    for (uint32_t byte = 0; byte < 256; ++byte) {
        const bool printable =
            (byte >= 0x21 && byte <= 0x7e) || (byte >= 0xa1 && byte <= 0xac) || byte >= 0xae;
        symbols[byte] = utf8(printable ? byte : 256 + extra++);
    }
    return symbols;
}

std::string fixture() {
    const auto symbols = byte_symbols();
    auto vocab = nlohmann::json::object();
    for (int32_t byte = 0; byte < 256; ++byte)
        vocab[symbols[static_cast<std::size_t>(byte)]] = byte;
    // " " + 0xC2 (lead of U+00BD), 0xB9 + 0xE0 (across two Devanagari characters),
    // " " + 0xC3 (lead of U+00E9).
    const std::vector<std::pair<int, int>> pairs{{0x20, 0xc2}, {0xb9, 0xe0}, {0x20, 0xc3}};
    auto merges = nlohmann::json::array();
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& left = symbols[static_cast<std::size_t>(pairs[i].first)];
        const auto& right = symbols[static_cast<std::size_t>(pairs[i].second)];
        vocab[left + right] = 256 + static_cast<int32_t>(i);
        merges.push_back(nlohmann::json::array({left, right}));
    }
    vocab["aa"] = 259;
    merges.push_back(nlohmann::json::array({"a", "a"}));
    vocab["aaaa"] = 260;
    merges.push_back(nlohmann::json::array({"aa", "aa"}));
    vocab["xy"] = 262;
    vocab["axy"] = 263;
    vocab["axyx"] = 264;
    merges.push_back(nlohmann::json::array({"a", "xy"}));
    merges.push_back(nlohmann::json::array({"axy", "x"}));
    merges.push_back(nlohmann::json::array({"x", "y"}));
    vocab["\xe2\x96\x81"] = 261; // A vocabulary entry does not change the ByteLevel operator.
    nlohmann::json split = {{"type", "Split"},
                            {"pattern", {{"Regex", kSplitPattern}}},
                            {"behavior", "Isolated"},
                            {"invert", false}};
    nlohmann::json byte_level = {{"type", "ByteLevel"},
                                 {"add_prefix_space", false},
                                 {"trim_offsets", true},
                                 {"use_regex", false}};
    nlohmann::json tokenizer = {
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}},
        {"normalizer", {{"type", "NFC"}}},
        {"pre_tokenizer",
         {{"type", "Sequence"}, {"pretokenizers", nlohmann::json::array({split, byte_level})}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", nlohmann::json::array()}};
    return tokenizer.dump();
}

struct Case {
    const char* what;
    std::string text;
    std::vector<int32_t> ids;
};

} // namespace

int main() {
    const std::vector<Case> cases{
        {"NFC composes e + combining acute", "Cafe\xcc\x81", {67, 97, 102, 195, 169}},
        {"NFC maps a CJK compatibility ideograph", "\xef\xa4\x80", {232, 177, 136}},
        {"a vulgar fraction is a number, split from the space", "x \xc2\xbd", {120, 32, 194, 189}},
        {"a spacing vowel sign is not a letter",
         "\xe0\xa4\xb9\xe0\xa4\xbf",
         {224, 164, 185, 224, 164, 191}},
        {"ByteLevel keeps the space byte even with a SentencePiece marker in the vocabulary",
         "a b",
         {97, 32, 98}},
        {"overlapping merges resolve left to right", "aaaaa", {260, 97}},
        {"a newly formed higher-priority pair preempts a queued pair", "axyxy", {264, 121}},
        {"a merge inside one pre-token applies", "x \xc3\xa9", {120, 258, 169}},
    };
    int failures = 0;
    try {
        const auto json = fixture();
        const auto tokenizer = trtmc::audioflamingo3::CreateBpeTokenizer(json.data(), json.size());
        if (tokenizer->decode({260, 97}) != "aaaaa")
            throw std::runtime_error("merged tokens did not decode to their original bytes");
        auto invalid = nlohmann::json::parse(json);
        invalid["decoder"]["type"] = "Unsupported";
        const auto invalid_json = invalid.dump();
        bool refused = false;
        try {
            trtmc::audioflamingo3::CreateBpeTokenizer(invalid_json.data(), invalid_json.size());
        } catch (const std::runtime_error&) {
            refused = true;
        }
        if (!refused)
            throw std::runtime_error("unsupported decoder was accepted");
        for (const auto* missing : {"content", "id"}) {
            auto incomplete = nlohmann::json::parse(json);
            nlohmann::json token = {{"content", "<example>"}, {"id", 265}};
            token.erase(missing);
            incomplete["added_tokens"].push_back(token);
            const auto token_json = incomplete.dump();
            refused = false;
            try {
                trtmc::audioflamingo3::CreateBpeTokenizer(token_json.data(), token_json.size());
            } catch (const nlohmann::json::out_of_range&) {
                refused = true;
            }
            if (!refused)
                throw std::runtime_error("an incomplete added token was accepted");
        }
        for (const auto& c : cases) {
            if (tokenizer->encode(c.text) != c.ids) {
                ++failures;
                std::cerr << "FAIL: " << c.what << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "audioflamingo3 tokenizer checks passed\n";
    return 0;
}
