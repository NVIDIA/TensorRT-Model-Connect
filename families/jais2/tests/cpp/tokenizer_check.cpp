/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/jais2/runtime/greedy.h"
#include "families/jais2/runtime/json.h"
#include "families/jais2/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unicode/unistr.h>

namespace {
void check_cpu_contract() {
    using Json = nlohmann::json;
    try {
        static_cast<void>(trtmc::jais2::parse_no_duplicates(R"({"size":2,"size":3})"));
        throw std::runtime_error("Duplicate Jais 2 JSON keys were accepted");
    } catch (const std::invalid_argument&) {
    }
    const std::string trailing_nul{"{}\0{}", 5};
    try {
        static_cast<void>(trtmc::jais2::parse_no_duplicates(trailing_nul));
        throw std::logic_error("Jais 2 accepted trailing data after a raw NUL");
    } catch (const std::invalid_argument&) {
    }
    auto vocab = Json::object();
    int extra = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const bool literal =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        std::string key;
        icu::UnicodeString(static_cast<UChar32>(literal ? byte : extra++)).toUTF8String(key);
        vocab[key] = byte;
    }
    vocab["ab"] = 256;
    vocab["bc"] = 257;
    vocab["bca"] = 258;
    vocab["abca"] = 259;
    vocab["34"] = 260;
    vocab["234"] = 261;
    vocab["123"] = 262;
    vocab["ĠĠ"] = 263;
    vocab["ĠĠĠ"] = 264;
    vocab["12"] = 265;
    Json source = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"padding", nullptr},
        {"truncation", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"behavior", "Isolated"},
                {"invert", false},
                {"pattern",
                 {{"Regex",
                   R"REGEX((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1})REGEX"}}}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"post_processor",
         {
             {"type", "Sequence"},
             {"processors",
              Json::array({
                  {{"type", "ByteLevel"}},
                  {{"type", "TemplateProcessing"},
                   {"single", Json::array({{{"SpecialToken", {{"id", "<stop>"}, {"type_id", 0}}}},
                                           {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})},
                   {"special_tokens",
                    {{"<stop>", {{"id", "<stop>"}, {"ids", {266}}, {"tokens", {"<stop>"}}}}}}},
              })},
         }},
        {"decoder", {{"type", "ByteLevel"}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"end_of_word_suffix", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"byte_fallback", false},
          {"fuse_unk", false},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", Json::array({{"bc", "a"},
                                  {"b", "c"},
                                  {"a", "b"},
                                  {"Ġ", "Ġ"},
                                  {"ĠĠ", "Ġ"},
                                  {"1", "2"},
                                  {"12", "3"},
                                  {"3", "4"},
                                  {"2", "34"}})}}},
        {"added_tokens", Json::array({{{"id", 266},
                                       {"content", "<stop>"},
                                       {"special", true},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false}}})},
    };
    auto mixed = source["added_tokens"][0];
    mixed["content"] = "é🙂";
    mixed["id"] = 267;
    mixed["special"] = false;
    source["added_tokens"].push_back(mixed);
    auto incompatible = source;
    incompatible["version"] = "2.0";
    try {
        const trtmc::jais2::Tokenizer wrong_version(incompatible.dump(), 268);
        throw std::logic_error("Jais 2 accepted an unsupported tokenizer version");
    } catch (const std::invalid_argument&) {
    }
    const trtmc::jais2::Tokenizer tokenizer(source.dump(), 268);
    if (tokenizer.vocab_size() != 268 || tokenizer.bos_id() != 266 ||
        tokenizer.encode("abca<stop>", 4) != std::vector<std::int32_t>{266, 97, 258, 266} ||
        tokenizer.decode({266, 259}) != "abca" || tokenizer.decode({267}) != "é🙂" ||
        tokenizer.encode("e\xCC\x81", 4) == tokenizer.encode("\xC3\xA9", 4) ||
        tokenizer.encode("", 1) != std::vector<std::int32_t>{266})
        throw std::runtime_error("Jais 2 tokenizer disagrees with its BOS/ByteLevel contract");
    if (tokenizer.encode("   ", 4) != std::vector<std::int32_t>{266, 263, 32})
        throw std::runtime_error("Jais 2 must preserve the declared terminal whitespace chunks");
    // Unicode 16 numbers and Unicode 17 additions take different split branches.
    if (tokenizer.encode("1234", 8) != std::vector<std::int32_t>{266, 262, 52} ||
        tokenizer.encode("1\U00010D40234", 12).back() != 260 ||
        tokenizer.encode("1\U00011DE0234", 12).back() != 261)
        throw std::runtime_error("Jais 2 tokenizer used host Unicode categories");
    try {
        static_cast<void>(tokenizer.encode("\xFF", 4));
        throw std::logic_error("Jais 2 accepted invalid UTF-8");
    } catch (const std::invalid_argument&) {
    }
    std::vector<float> logits(262, 0.0F);
    logits[260] = 1.0F;
    logits[261] = 2.0F;
    if (trtmc::jais2::greedy_token(logits.data(), 262) != 261)
        throw std::runtime_error("Jais 2 excluded the highest-scoring vocabulary token");
    for (const auto size : {0, -1}) {
        try {
            static_cast<void>(trtmc::jais2::greedy_token(logits.data(), size));
            throw std::logic_error("Jais 2 accepted an empty or negative logits extent");
        } catch (const std::invalid_argument&) {
        }
    }
    try {
        static_cast<void>(trtmc::jais2::greedy_token(nullptr, 262));
        throw std::logic_error("Jais 2 accepted a missing logits buffer");
    } catch (const std::invalid_argument&) {
    }
    logits[261] = std::numeric_limits<float>::quiet_NaN();
    try {
        static_cast<void>(trtmc::jais2::greedy_token(logits.data(), 262));
        throw std::logic_error("Jais 2 accepted a non-finite logit at the last vocabulary row");
    } catch (const std::runtime_error&) {
    }
    try {
        static_cast<void>(tokenizer.encode("abca<stop>", 2));
        throw std::runtime_error("Jais 2 tokenizer exceeded the supplied budget");
    } catch (const std::invalid_argument&) {
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            check_cpu_contract();
            return 0;
        }
        if (argc != 3 && argc != 4)
            return 2;
        std::ifstream stream(argv[1], std::ios::binary);
        if (!stream)
            throw std::runtime_error("Could not open tokenizer file");
        const std::string json{std::istreambuf_iterator<char>(stream), {}};
        const auto vocab_size = std::stoi(argv[2]);
        if (vocab_size < 1 || vocab_size > 262144)
            throw std::invalid_argument("Invalid test vocabulary extent");
        const trtmc::jais2::Tokenizer tokenizer(json, vocab_size);
        auto answers = nlohmann::json::array();
        if (argc == 4) {
            if (std::string_view(argv[3]) != "--decode-vocab")
                return 2;
            for (std::int32_t id = 0; id < vocab_size; ++id)
                answers.push_back(tokenizer.decode({id}));
        } else {
            const auto requests = nlohmann::json::parse(std::cin);
            for (const auto& request : requests) {
                const auto tokens = tokenizer.encode(request.get<std::string>(), 4096);
                answers.push_back({{"ids", tokens}, {"text", tokenizer.decode(tokens)}});
            }
        }
        std::cout << answers.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
