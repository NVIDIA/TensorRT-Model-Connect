/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4_moe/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/unistr.h>

namespace {
using nlohmann::json;
using trtmc::glm4_moe::Tokenizer;

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

json example() {
    json vocabulary = json::object();
    int extra = 256;
    for (int value = 0; value < 256; ++value) {
        const bool printable =
            (value >= 33 && value <= 126) || (value >= 161 && value <= 172) || value >= 174;
        std::string token;
        icu::UnicodeString(static_cast<UChar32>(printable ? value : extra++)).toUTF8String(token);
        vocabulary[token] = value;
    }
    vocabulary["aa"] = 256;
    vocabulary["aaaa"] = 257;
    return {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"post_processor", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           json::array({
               {{"type", "Split"},
                {"behavior", "Isolated"},
                {"invert", false},
                // Split regex from zai-org/GLM-4.5-Air @ a24ceef6ce4f3536971efe9b778bdaa1bab18daa
                // (MIT License; see families/glm4_moe/NOTICE).
                {"pattern",
                 {{"Regex",
                   R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}}},
               {{"type", "ByteLevel"},
                {"add_prefix_space", false},
                {"trim_offsets", true},
                {"use_regex", false}},
           })}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model",
         {{"type", "BPE"},
          {"byte_fallback", false},
          {"fuse_unk", false},
          {"ignore_merges", true},
          {"vocab", vocabulary},
          {"merges", json::array({json::array({"a", "a"}), json::array({"aa", "aa"})})}}},
        {"added_tokens", json::array({
                             {{"id", 258},
                              {"content", "<stop>"},
                              {"special", true},
                              {"normalized", false},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false}},
                             {{"id", 259},
                              {"content", "<think>"},
                              {"special", false},
                              {"normalized", false},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false}},
                             {{"id", 260},
                              {"content", "éx"},
                              {"special", false},
                              {"normalized", false},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false}},
                             {{"id", 261},
                              {"content", "é你"},
                              {"special", false},
                              {"normalized", false},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false}},
                         })},
    };
}

template <typename Action>
void rejects(Action action, const char* expected_substring = nullptr) {
    try {
        action();
    } catch (const std::invalid_argument& error) {
        if (expected_substring != nullptr &&
            std::string_view(error.what()).find(expected_substring) == std::string_view::npos) {
            throw std::runtime_error(std::string("unexpected diagnostic: ") + error.what());
        }
        return;
    }
    throw std::runtime_error("expected an invalid tokenizer input to fail");
}

void contracts() {
    auto fixture = example();
    Tokenizer tokenizer(fixture.dump());
    const std::vector<std::int32_t> expected{258, 259, 257, 256, 195, 169};
    check(tokenizer.encode("<stop><think>aaaaaaé", 6) == expected, "merges and added tokens");
    check(tokenizer.decode(expected) == "<think>aaaaaaé",
          "skips special and preserves non-special added token");
    // ByteLevel decodes non-special added tokens too: 'é' (U+00E9) maps to byte 0xE9 (invalid lone
    // UTF-8 byte -> replacement char) and combines with preceding byte fragment 0xC3.
    check(tokenizer.decode({260}) == "\xEF\xBF\xBD"
                                     "x",
          "ByteLevel-decodes non-ASCII non-special added token");
    check(tokenizer.decode({195, 260}) == "\xEF\xBF\xBD\xEF\xBF\xBD"
                                          "x",
          "ByteLevel-decodes byte fragment before non-ASCII added token");
    check(tokenizer.decode({261}) == "é你",
          "preserves mixed ByteLevel and non-ByteLevel token verbatim");
    rejects([&] { tokenizer.encode("<stop><think>aaaaaaé", 5); }, "token budget");
    rejects([&] { tokenizer.encode(std::string(100000, 'a'), 1); }, "token budget");
    rejects([&] { tokenizer.encode(std::string(1, static_cast<char>(0xff)), 32); }, "UTF-8");
    rejects(
        [&] {
            std::string with_nul = fixture.dump();
            with_nul.push_back('\0');
            Tokenizer invalid(with_nul);
        },
        "NUL");
    rejects(
        [&] {
            std::string dup_top = fixture.dump();
            dup_top.insert(dup_top.size() - 1, ",\"version\":\"1.0\"");
            Tokenizer invalid(dup_top);
        },
        "duplicate key");
    rejects(
        [&] {
            auto raw = fixture.dump();
            const auto pos = raw.find("\"aaaa\":257");
            check(pos != std::string::npos, "fixture vocab anchor");
            raw.insert(pos, "\"aaaa\":257,");
            Tokenizer invalid(raw);
        },
        "duplicate key");
    auto bad_vocab = fixture;
    bad_vocab["model"]["vocab"]["b"] = bad_vocab["model"]["vocab"]["a"];
    rejects([&] { Tokenizer invalid(bad_vocab.dump()); }, "duplicate");
    auto missing_byte = fixture;
    const auto b_id = missing_byte["model"]["vocab"]["b"];
    missing_byte["model"]["vocab"].erase("b");
    missing_byte["model"]["vocab"]["bb"] = b_id;
    rejects([&] { Tokenizer invalid(missing_byte.dump()); }, "byte-level symbol");
    auto bad_regex = fixture;
    bad_regex["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "\\p{L}+";
    rejects([&] { Tokenizer invalid(bad_regex.dump()); }, "pre-tokenizer");
    auto bad_decoder_opt = fixture;
    bad_decoder_opt["decoder"]["trim_offsets"] = "true";
    rejects([&] { Tokenizer invalid(bad_decoder_opt.dump()); }, "must be a boolean");
    auto missing_decoder_opt = fixture;
    missing_decoder_opt["decoder"].erase("trim_offsets");
    rejects([&] { Tokenizer invalid(missing_decoder_opt.dump()); }, "must be a boolean");
    auto bad_post_opt = fixture;
    bad_post_opt["post_processor"] = {
        {"type", "ByteLevel"}, {"add_prefix_space", "false"}, {"trim_offsets", true}};
    rejects([&] { Tokenizer invalid(bad_post_opt.dump()); }, "must be a boolean");
    auto swapped_added = fixture;
    std::swap(swapped_added["added_tokens"][0], swapped_added["added_tokens"][1]);
    rejects([&] { Tokenizer invalid(swapped_added.dump()); }, "strictly ascending");
    fixture["model"]["merges"][0] = json::array({"a", "b"});
    rejects([&] { Tokenizer invalid(fixture.dump()); }, "merge");
}

void probe(const char* filename) {
    std::ifstream in(filename, std::ios::binary);
    check(in.good(), "could not read tokenizer");
    const std::string serialized(std::istreambuf_iterator<char>(in), {});
    Tokenizer tokenizer(serialized);
    const auto queries = json::parse(std::cin);
    for (const auto& query : queries) {
        const auto ids = tokenizer.encode(query.get<std::string>(), 32768);
        std::cout << json{{"ids", ids}, {"decoded", tokenizer.decode(ids)}}.dump() << '\n';
    }
}

void decode_probe(const char* filename) {
    std::ifstream in(filename, std::ios::binary);
    check(in.good(), "could not read tokenizer");
    const std::string serialized(std::istreambuf_iterator<char>(in), {});
    Tokenizer tokenizer(serialized);
    const auto sequences = json::parse(std::cin);
    for (const auto& seq : sequences) {
        const auto ids = seq.get<std::vector<std::int32_t>>();
        std::cout << json(tokenizer.decode(ids)).dump() << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--decode")
            decode_probe(argv[2]);
        else if (argc == 2)
            probe(argv[1]);
        else
            contracts();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
