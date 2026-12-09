/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zamba/runtime/greedy.h"
#include "families/zamba/runtime/json.h"
#include "families/zamba/runtime/tokenizer.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using trtmc::zamba::greedy_token;
using trtmc::zamba::parse_no_duplicates;
using trtmc::zamba::Tokenizer;

void require(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <typename Fn>
void require_throws(Fn&& fn, const char* expected_substr, const char* msg) {
    try {
        fn();
    } catch (const std::exception& exc) {
        if (std::string_view(exc.what()).find(expected_substr) == std::string_view::npos) {
            throw std::runtime_error(std::string(msg) + " (unexpected diagnostic: " + exc.what() +
                                     ")");
        }
        return;
    }
    throw std::runtime_error(msg);
}

Json make_minimal_tokenizer_json() {
    Json vocab = Json::object();
    vocab["[PAD]"] = 0;
    vocab["<|im_start|>"] = 1;
    vocab["<|im_end|>"] = 2;
    int next_id = 3;
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab[buf] = next_id++;
    }
    const std::string meta = "\xE2\x96\x81";
    vocab[meta] = next_id++;
    vocab["a"] = next_id++;
    vocab["b"] = next_id++;
    vocab["c"] = next_id++;
    vocab[meta + "a"] = next_id++;
    vocab["ab"] = next_id++;
    vocab[meta + "ab"] = next_id++;

    return Json{
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", Json::array({
                             {{"id", 0},
                              {"content", "[PAD]"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", 1},
                              {"content", "<|im_start|>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", 2},
                              {"content", "<|im_end|>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                         })},
        {"normalizer",
         {{"type", "Sequence"},
          {"normalizers",
           Json::array({
               {{"type", "Prepend"}, {"prepend", meta}},
               {{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", meta}},
           })}}},
        {"pre_tokenizer", nullptr},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single", Json::array({
                         {{"SpecialToken", {{"id", "<|im_start|>"}, {"type_id", 0}}}},
                         {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                     })},
          {"special_tokens",
           {{"<|im_start|>",
             {{"id", "<|im_start|>"},
              {"ids", Json::array({1})},
              {"tokens", Json::array({"<|im_start|>"})}}}}}}},
        {"decoder",
         {{"type", "Sequence"},
          {"decoders", Json::array({
                           {{"type", "Replace"}, {"pattern", {{"String", meta}}}, {"content", " "}},
                           {{"type", "ByteFallback"}},
                           {{"type", "Fuse"}},
                           {{"type", "Strip"}, {"content", " "}, {"start", 1}, {"stop", 0}},
                       })}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", true},
          {"byte_fallback", true},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", Json::array({meta + " a", "a b", meta + "a b"})}}},
    };
}

void run_unit_tests() {
    // JSON duplicate key & raw NUL rejection (escaped \u0000 remains valid).
    require_throws([] { (void)parse_no_duplicates(R"({"a":1,"a":2})"); }, "Repeated Zamba JSON",
                   "duplicate JSON key must throw");
    {
        const std::string with_nul = std::string("{\"a\":1}") + '\0' + "trailing";
        require_throws([&] { (void)parse_no_duplicates(with_nul); }, "raw NUL byte",
                       "raw NUL byte must throw");
        const auto escaped = parse_no_duplicates(R"({"s":"\u0000"})");
        require(escaped.at("s").get<std::string>() == std::string(1, '\0'),
                "escaped \\u0000 must still parse");
    }

    // Greedy argmax & non-finite check (including padded embedding vocab > tokenizer vocab)
    const float logits[] = {-1.0f, 2.5f, 2.5f, 9.0f};
    require(greedy_token(logits, 3) == 1, "greedy_token must restrict argmax to tokenizer vocab");
    const float bad[] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    require_throws([&] { (void)greedy_token(bad, 2); }, "Non-finite", "NaN logits must throw");
    const float inf_logits[] = {1.0f, std::numeric_limits<float>::infinity()};
    require_throws([&] { (void)greedy_token(inf_logits, 2); }, "Non-finite",
                   "Inf logits must throw");

    // Minimal SentencePiece BPE tokenizer
    const Json spec = make_minimal_tokenizer_json();
    const Tokenizer tok(spec.dump(), 512, 1);
    const auto ids = tok.encode("ab c", 32, true);
    // Expected: [<|im_start|>, "▁ab", "▁", "c"]
    require(ids.size() == 4 && ids[0] == 1, "BOS and BPE merge expected");
    require(tok.decode(ids, true) == "ab c", "roundtrip decode must match 'ab c'");

    // Added token isolation: <|im_end|> never enters base BPE, each segment gets Prepend("▁").
    // Segment "a" -> ["▁a"]; added token -> [<|im_end|>]; segment "b" -> ["▁", "b"].
    const auto split_ids = tok.encode("a<|im_end|>b", 32, true);
    require(split_ids.size() == 5 && split_ids[0] == 1 && split_ids[2] == 2,
            "added token must split segments");

    // The longer token must win at the same offset, even when the shorter one is listed first.
    Json overlapping = spec;
    const auto first_added = static_cast<std::int32_t>(overlapping["model"]["vocab"].size());
    auto add_token = [&](const std::string& text, std::int32_t id) {
        overlapping["added_tokens"].push_back({{"id", id},
                                               {"content", text},
                                               {"single_word", false},
                                               {"lstrip", false},
                                               {"rstrip", false},
                                               {"normalized", false},
                                               {"special", false}});
    };
    add_token("<prefix", first_added);
    add_token("<prefix-long>", first_added + 1);
    const Tokenizer overlap(overlapping.dump(), 512, 1);
    require(overlap.encode("<prefix-long><prefix", 2, false) ==
                std::vector<std::int32_t>{first_added + 1, first_added},
            "leftmost longest added-token matches must be preserved");

    const std::string repeated(32768, 'a');
    const std::string long_token = repeated + "b";
    add_token("aba", first_added + 2);
    add_token("cabaq", first_added + 3);
    add_token(long_token, first_added + 4);
    const Tokenizer long_tokens(overlapping.dump(), 512, 1);
    require(long_tokens.encode(long_token, 1, false) == std::vector<std::int32_t>{first_added + 4},
            "a long added token must remain matched as one token");
    require(long_tokens.encode(repeated, repeated.size() + 1, false) ==
                tok.encode(repeated, repeated.size() + 1, false),
            "an incomplete long match must still enter BPE");
    require(long_tokens.encode("abaq", 8, false).front() == first_added + 2,
            "a suffix of the reversed match path must produce the shorter token");

    const std::string block_crossing = std::string(65535, 'c') + "<prefix-long>";
    require(long_tokens.encode(block_crossing, block_crossing.size() + 1, false).back() ==
                first_added + 1,
            "an added token must match across a scan-window boundary");

    // Byte fallback on unknown UTF-8 glyph (中 = E4 B8 AD) and malformed UTF-8 (FF, E4 B8).
    const auto zh_ids = tok.encode("\xE4\xB8\xAD", 32, false);
    require(zh_ids.size() == 4, "metaspace + 3 UTF-8 bytes for unknown glyph");
    require(tok.decode(zh_ids, true) == "\xE4\xB8\xAD", "valid UTF-8 byte fallback roundtrip");

    // Malformed UTF-8 bytes must not read past end or produce raw invalid bytes.
    const std::string bad_utf8("\xE4\xB8", 2);
    const auto bad_ids = tok.encode(bad_utf8, 32, false);
    require(bad_ids.size() == 3, "metaspace + 2 invalid UTF-8 fallback bytes");
    require(tok.decode(bad_ids, true) == "\xEF\xBF\xBD\xEF\xBF\xBD",
            "invalid UTF-8 byte run must decode to replacement chars");

    // Contiguous byte fallback run with mixed valid+invalid bytes replaces entire run.
    require(tok.decode({3 + 0x61, 3 + 0xE4, 3 + 0xB8}, true) ==
                "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD",
            "invalid byte run replaces every byte in run");

    // Token budget enforcement (including pre-allocation bound).
    require_throws([&] { (void)tok.encode("ab c", 2, true); }, "token budget",
                   "budget overflow must throw");
    require_throws([&] { (void)tok.encode(std::string(10000, 'a'), 4, true); }, "token budget",
                   "huge prompt over budget must throw");

    // Reject invalid tokenizer mutations with expected diagnostic verification.
    {
        Json bad_ver = spec;
        bad_ver["version"] = "2.0";
        require_throws([&] { Tokenizer(bad_ver.dump(), 512, 1); }, "version 1.0",
                       "bad version must throw");
    }
    {
        Json mixed = spec;
        mixed["model"]["merges"] = Json::array({"a b", Json::array({"a", "b"})});
        require_throws([&] { Tokenizer(mixed.dump(), 512, 1); }, "merge",
                       "mixed merges must throw");
    }
    {
        Json bad_bos = spec;
        require_throws([&] { Tokenizer(bad_bos.dump(), 512, 2); }, "BOS does not match",
                       "BOS mismatch must throw");
    }
    {
        Json too_small = spec;
        require_throws([&] { Tokenizer(too_small.dump(), 10, 1); }, "vocab",
                       "vocab > model_vocab_size must throw");
    }
    {
        Json bad_seq = spec;
        bad_seq["post_processor"]["single"][1]["Sequence"]["id"] = "B";
        require_throws([&] { Tokenizer(bad_seq.dump(), 512, 1); }, "single template",
                       "TemplateProcessing Sequence id != A must throw");
    }
    {
        Json missing_tid = spec;
        missing_tid["post_processor"]["single"][0]["SpecialToken"].erase("type_id");
        require_throws([&] { Tokenizer(missing_tid.dump(), 512, 1); }, "single template",
                       "missing SpecialToken type_id must throw");
    }
    {
        Json neg_tid = spec;
        neg_tid["post_processor"]["single"][1]["Sequence"]["type_id"] = -1;
        require_throws([&] { Tokenizer(neg_tid.dump(), 512, 1); }, "single template",
                       "negative Sequence type_id must throw");
    }
    {
        Json bad_tokens = spec;
        bad_tokens["post_processor"]["special_tokens"]["<|im_start|>"]["tokens"] =
            Json::array({"wrong"});
        require_throws([&] { Tokenizer(bad_tokens.dump(), 512, 1); }, "special_tokens BOS entry",
                       "mismatched special_tokens BOS tokens must throw");
    }
    {
        Json float_strip = spec;
        float_strip["decoder"]["decoders"][3]["start"] = 1.0;
        require_throws([&] { Tokenizer(float_strip.dump(), 512, 1); }, "decoder layout",
                       "float Strip start count must throw");
    }
    {
        Json bad_id = spec;
        bad_id["added_tokens"].push_back({{"id", 999},
                                          {"content", "<gap>"},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false},
                                          {"special", true}});
        require_throws([&] { Tokenizer(bad_id.dump(), 2000, 1); }, "contiguous",
                       "noncontiguous added token ID must throw");
    }
}

int run_cli_bridge(const std::string& tok_path, const std::string& cases_path) {
    std::ifstream tf(tok_path, std::ios::binary);
    if (!tf)
        throw std::runtime_error("Cannot open tokenizer.json");
    std::ostringstream tss;
    tss << tf.rdbuf();

    std::ifstream cf(cases_path, std::ios::binary);
    if (!cf)
        throw std::runtime_error("Cannot open cases json");
    const Json cases = Json::parse(cf);
    const auto vocab_limit = cases.at("vocab_size").get<std::int32_t>();
    const auto bos_id = cases.at("bos_token_id").get<std::int32_t>();
    const Tokenizer tok(tss.str(), vocab_limit, bos_id);

    Json results = Json::object();
    Json encoded = Json::array();
    for (const auto& text : cases.at("encode")) {
        const auto s = text.get<std::string>();
        const auto ids_spec = tok.encode(s, 4096, true);
        const auto ids_no = tok.encode(s, 4096, false);
        encoded.push_back({{"with_special", ids_spec},
                           {"without_special", ids_no},
                           {"decoded_skip", tok.decode(ids_spec, true)},
                           {"decoded_keep", tok.decode(ids_spec, false)}});
    }
    Json decoded = Json::array();
    for (const auto& id_list : cases.at("decode")) {
        const auto ids = id_list.get<std::vector<std::int32_t>>();
        decoded.push_back({{"skip", tok.decode(ids, true)}, {"keep", tok.decode(ids, false)}});
    }
    results["encode"] = std::move(encoded);
    results["decode"] = std::move(decoded);
    std::cout << results.dump() << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--bridge")
            return run_cli_bridge(argv[2], argv[3]);
        if (argc == 1) {
            run_unit_tests();
            return 0;
        }
        std::cerr << "Usage: " << argv[0] << " [--bridge TOKENIZER.json CASES.json]\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "test_zamba_tokenizer error: " << error.what() << '\n';
        return 1;
    }
}
