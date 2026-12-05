/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/unistr.h>

namespace {
using nlohmann::json;
using trtmc::cohere::Tokenizer;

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
        {"normalizer", {{"type", "NFC"}}},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single", json::array({{{"SpecialToken", {{"id", "<BOS_TOKEN>"}, {"type_id", 0}}}},
                                  {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", json::array({
                                {{"type", "Digits"}, {"individual_digits", true}},
                                {{"type", "ByteLevel"},
                                 {"add_prefix_space", false},
                                 {"trim_offsets", true},
                                 {"use_regex", true}},
                            })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"model",
         {{"type", "BPE"},
          {"byte_fallback", false},
          {"fuse_unk", false},
          {"ignore_merges", false},
          {"vocab", vocabulary},
          {"merges", json::array({json::array({"a", "a"}), json::array({"aa", "aa"})})}}},
        {"added_tokens", json::array({{{"id", 258},
                                       {"content", "<stop>"},
                                       {"special", true},
                                       {"normalized", false},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false}}})},
    };
}

template <typename Action>
void rejects(Action action, const std::string& reason = "") {
    try {
        action();
    } catch (const std::invalid_argument& error) {
        check(std::string(error.what()).find(reason) != std::string::npos,
              "an invalid tokenizer input failed for another reason");
        return;
    }
    throw std::runtime_error("expected an invalid tokenizer input to fail");
}

void contracts() {
    auto fixture = example();
    Tokenizer tokenizer(fixture.dump());
    const std::vector<std::int32_t> expected{258, 257, 256, 195, 169};
    check(tokenizer.encode("<stop>aaaaaaé", 5) == expected, "merges and added token");
    check(tokenizer.decode(expected) == "aaaaaaé", "byte-level decode");
    // NFC composes e + U+0301 into é before the byte-level split.
    check(tokenizer.encode("e\xcc\x81", 4) == std::vector<std::int32_t>{195, 169}, "NFC");
    // Each digit is its own piece, so "aa" between digits still merges once.
    check(tokenizer.encode("1aa2", 4) == std::vector<std::int32_t>{49, 256, 50}, "digits");
    rejects([&] { tokenizer.encode("<stop>aaaaaaé", 4); });
    rejects([&] { tokenizer.encode(std::string(1, static_cast<char>(0xff)), 32); });
    auto bad_vocab = fixture;
    bad_vocab["model"]["vocab"]["b"] = bad_vocab["model"]["vocab"]["a"];
    rejects([&] { Tokenizer invalid(bad_vocab.dump()); });
    auto missing_byte = fixture;
    missing_byte["model"]["vocab"].erase("b");
    missing_byte["model"]["vocab"]["aaaa"] = 98;
    // Keep the IDs contiguous so the missing byte symbol is the only defect.
    missing_byte["added_tokens"][0]["id"] = 257;
    rejects([&] { Tokenizer invalid(missing_byte.dump()); }, "lacks a byte-level symbol");
    fixture["model"]["merges"][0] = json::array({"a", "b"});
    rejects([&] { Tokenizer invalid(fixture.dump()); });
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
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2)
            probe(argv[1]);
        else
            contracts();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
