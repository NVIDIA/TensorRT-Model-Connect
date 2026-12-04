/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/unistr.h>

namespace {
using nlohmann::json;
using trtmc::glm4::Tokenizer;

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
                {"pattern", {{"Regex", "\\p{L}+"}}}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"model",
         {{"type", "BPE"},
          {"byte_fallback", false},
          {"fuse_unk", false},
          {"ignore_merges", true},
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
void rejects(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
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
    rejects([&] { tokenizer.encode("<stop>aaaaaaé", 4); });
    rejects([&] { tokenizer.encode(std::string(1, static_cast<char>(0xff)), 32); });
    auto bad_vocab = fixture;
    bad_vocab["model"]["vocab"]["b"] = bad_vocab["model"]["vocab"]["a"];
    rejects([&] { Tokenizer invalid(bad_vocab.dump()); });
    auto missing_byte = fixture;
    missing_byte["model"]["vocab"].erase("b");
    missing_byte["model"]["vocab"]["aaaa"] = 98;
    rejects([&] { Tokenizer invalid(missing_byte.dump()); });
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
