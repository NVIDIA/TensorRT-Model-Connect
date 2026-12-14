/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dbrx/runtime/greedy.h"
#include "families/dbrx/runtime/json.h"
#include "families/dbrx/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unicode/unistr.h>
#include <vector>

namespace {

template <typename Ex, typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const Ex&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(message);
}

nlohmann::json base_tokenizer_json() {
    using Json = nlohmann::json;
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
    return Json{
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"padding", nullptr},
        {"truncation", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", Json::array({
                                {{"type", "Split"},
                                 {"behavior", "Removed"},
                                 {"invert", true},
                                 {"pattern", {{"Regex", "(?i:'s)|[a-z]+|[^\\s]+"}}}},
                                {{"type", "ByteLevel"},
                                 {"add_prefix_space", false},
                                 {"trim_offsets", true},
                                 {"use_regex", false}},
                            })}}},
        {"post_processor", nullptr},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"end_of_word_suffix", ""},
          {"continuing_subword_prefix", ""},
          {"byte_fallback", false},
          {"fuse_unk", false},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", Json::array({{"bc", "a"}, {"b", "c"}, {"a", "b"}})}}},
        {"added_tokens", Json::array({
                             {{"id", 259},
                              {"content", "<|endoftext|>"},
                              {"special", true},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false}},
                             {{"id", 260},
                              {"content", "\xC3\xA9\xF0\x9F\x99\x82"},
                              {"special", false},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false}},
                         })},
    };
}

void check_cpu_contract() {
    try {
        static_cast<void>(trtmc::dbrx::parse_no_duplicates(R"({"size":2,"size":3})"));
        throw std::runtime_error("Duplicate DBRX JSON keys were accepted");
    } catch (const std::invalid_argument&) {
    }

    const auto source = base_tokenizer_json();
    const trtmc::dbrx::Tokenizer tokenizer(source.dump(), 262);
    // Split(behavior="Removed", invert=true) drops unmatched spaces while keeping regex matches.
    if (tokenizer.vocab_size() != 261 ||
        tokenizer.encode("abca <|endoftext|>", 4) != std::vector<std::int32_t>{97, 258, 259} ||
        tokenizer.decode({97, 258, 259, 261}) != "abca" ||
        tokenizer.decode({260}) != "\xC3\xA9\xF0\x9F\x99\x82")
        throw std::runtime_error("DBRX tokenizer disagrees with its BPE/Split contract");

    // Unmatched bytes dropped by Split(behavior="Removed", invert=true) do not consume token
    // budget.
    const std::string padded = std::string(5000, ' ') + "abca";
    if (tokenizer.encode(padded, 2) != std::vector<std::int32_t>{97, 258})
        throw std::runtime_error("DBRX tokenizer counted dropped bytes against token budget");

    // Case-insensitive Unicode simple-fold split: (?i:'s) matches '\u017f (long s).
    const auto long_s = tokenizer.encode("'\xC5\xBF", 8);
    if (long_s.size() != 3)
        throw std::runtime_error("DBRX tokenizer did not match Unicode simple-fold split");

    // Truncated multi-byte UTF-8 sequence decodes with U+FFFD replacement without dropping valid
    // bytes.
    const std::string bad_utf8 = tokenizer.decode({0xE2, 0x82, 'a'});
    if (bad_utf8 != "\xEF\xBF\xBD"
                    "a")
        throw std::runtime_error("DBRX tokenizer mishandled truncated UTF-8 decode");

    // Greedy argmax checks the full model vocabulary, including IDs beyond tokenizer vocab_size.
    std::vector<float> logits(262, 0.0F);
    logits[260] = 1.0F;
    logits[261] = 2.0F;
    if (trtmc::dbrx::greedy_token(logits.data(), 262) != 261)
        throw std::runtime_error("DBRX excluded the top model ID without a tokenizer mapping");
    for (const auto size : {0, -1}) {
        expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(trtmc::dbrx::greedy_token(logits.data(), size)); },
            "DBRX accepted an empty or negative logits extent");
    }
    expect_throws<std::invalid_argument>(
        [] { static_cast<void>(trtmc::dbrx::greedy_token(nullptr, 262)); },
        "DBRX accepted a missing logits buffer");
    logits[261] = std::numeric_limits<float>::quiet_NaN();
    expect_throws<std::runtime_error>(
        [&] { static_cast<void>(trtmc::dbrx::greedy_token(logits.data(), 262)); },
        "DBRX accepted a non-finite logit");
    expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(tokenizer.encode("abca<|endoftext|>", 2)); },
        "DBRX tokenizer exceeded the supplied budget");

    // Reject non-1.0 version and noncontiguous added token IDs.
    auto bad_version = source;
    bad_version["version"] = "2.0";
    expect_throws<std::invalid_argument>(
        [&] { trtmc::dbrx::Tokenizer invalid(bad_version.dump(), 262); },
        "DBRX accepted unsupported tokenizer version");
    auto bad_added = source;
    bad_added["added_tokens"][1]["id"] = 261;
    expect_throws<std::invalid_argument>(
        [&] { trtmc::dbrx::Tokenizer invalid(bad_added.dump(), 262); },
        "DBRX accepted noncontiguous added token ID");

    // Large added-token vocabulary with overlapping prefixes matches leftmost-longest in linear
    // time.
    auto many_added = source;
    for (int i = 0; i < 1000; ++i) {
        many_added["added_tokens"].push_back({{"id", 261 + i},
                                              {"content", "<|tok_" + std::to_string(i) + "|>"},
                                              {"special", true},
                                              {"single_word", false},
                                              {"lstrip", false},
                                              {"rstrip", false},
                                              {"normalized", false}});
    }
    many_added["added_tokens"].push_back({{"id", 1261},
                                          {"content", "<|tok_1|>extra"},
                                          {"special", true},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false}});
    const trtmc::dbrx::Tokenizer large_tok(many_added.dump(), 1300);
    const std::string large_input = std::string(100000, ' ') + "<|tok_1|>extra<|tok_999|>";
    if (large_tok.encode(large_input, 4) != std::vector<std::int32_t>{1261, 261 + 999})
        throw std::runtime_error("DBRX trie matcher failed leftmost-longest on large added vocab");

    // Small KV profiles resolve omitted max_new_tokens against remaining capacity while still
    // rejecting explicit requests that exceed capacity.
    if (trtmc::dbrx::resolve_prefix_budget(32, std::nullopt) != 31 ||
        trtmc::dbrx::resolve_max_new_tokens(32, std::nullopt, 1) != 31 ||
        trtmc::dbrx::resolve_max_new_tokens(32, std::nullopt, 20) != 12 ||
        trtmc::dbrx::resolve_max_new_tokens(256, std::nullopt, 10) != 32 ||
        trtmc::dbrx::resolve_prefix_budget(32, 1) != 31 ||
        trtmc::dbrx::resolve_max_new_tokens(32, 1, 31) != 1)
        throw std::runtime_error("DBRX continuation budget resolution mismatch");
    expect_throws<std::invalid_argument>(
        [] { static_cast<void>(trtmc::dbrx::resolve_prefix_budget(32, 32)); },
        "DBRX accepted explicit max_new_tokens == capacity");
    expect_throws<std::invalid_argument>(
        [] { static_cast<void>(trtmc::dbrx::resolve_max_new_tokens(32, std::nullopt, 32)); },
        "DBRX accepted prefix filling entire capacity");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            check_cpu_contract();
            return 0;
        }
        if (argc != 2)
            return 2;
        std::ifstream stream(argv[1], std::ios::binary);
        if (!stream)
            throw std::runtime_error("Could not open tokenizer file");
        const std::string json{std::istreambuf_iterator<char>(stream), {}};
        const trtmc::dbrx::Tokenizer tokenizer(json, 100352);
        const auto requests = nlohmann::json::parse(std::cin);
        auto answers = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto tokens = tokenizer.encode(request.get<std::string>(), 4096);
            answers.push_back({{"ids", tokens}, {"text", tokenizer.decode(tokens)}});
        }
        std::cout << answers.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
