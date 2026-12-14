/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/nanbeige/runtime/greedy.h"
#include "families/nanbeige/runtime/json.h"
#include "families/nanbeige/runtime/tokenizer.h"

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
using trtmc::nanbeige::greedy_token;
using trtmc::nanbeige::parse_no_duplicates;
using trtmc::nanbeige::select_next_token;
using trtmc::nanbeige::Tokenizer;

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
    vocab["<unk>"] = 0;
    vocab["<s>"] = 1;
    vocab["</s>"] = 2;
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

    const int im_start = next_id++;
    const int im_end = next_id++;
    const int think_open = next_id++;
    const int think_close = next_id++;

    return Json{
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", Json::array({
                             {{"id", 0},
                              {"content", "<unk>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", true},
                              {"special", true}},
                             {{"id", 1},
                              {"content", "<s>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", true},
                              {"special", true}},
                             {{"id", 2},
                              {"content", "</s>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", true},
                              {"special", true}},
                             {{"id", im_start},
                              {"content", "<|im_start|>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", im_end},
                              {"content", "<|im_end|>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", false},
                              {"special", true}},
                             {{"id", think_open},
                              {"content", "<think>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", true},
                              {"special", false}},
                             {{"id", think_close},
                              {"content", "</think>"},
                              {"single_word", false},
                              {"lstrip", false},
                              {"rstrip", false},
                              {"normalized", true},
                              {"special", false}},
                         })},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Metaspace"},
          {"replacement", meta},
          {"prepend_scheme", "first"},
          {"split", false}}},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single", Json::array({
                         {{"SpecialToken", {{"id", "<|im_start|>"}, {"type_id", 0}}}},
                         {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                     })},
          {"special_tokens",
           {{"<|im_start|>",
             {{"id", "<|im_start|>"},
              {"ids", Json::array({im_start})},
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
          {"fuse_unk", false},
          {"byte_fallback", true},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", Json::array({Json::array({meta, "a"}), Json::array({"a", "b"}),
                                  Json::array({meta + "a", "b"})})}}},
    };
}

void run_unit_tests() {
    const Json spec = make_minimal_tokenizer_json();
    const int im_start = spec["added_tokens"][3]["id"].get<int>();
    const int think_open = spec["added_tokens"][5]["id"].get<int>();
    const int think_close = spec["added_tokens"][6]["id"].get<int>();
    const int total_tok = think_close + 1;
    const int padded_vocab = total_tok + 8;

    Tokenizer tok(spec.dump(), padded_vocab, im_start);
    require(tok.vocab_size() == total_tok, "unexpected tokenizer vocab size");
    require(tok.bos_id() == im_start, "unexpected bos id");

    // Prepend scheme 'first': leading "ab" gets metaspace -> "▁ab"; after added token it does not.
    const auto ids_plain = tok.encode("ab", 16, true);
    require(ids_plain.size() == 2 && ids_plain[0] == im_start &&
                ids_plain[1] == spec["model"]["vocab"]["\xE2\x96\x81"
                                                       "ab"]
                                    .get<int>(),
            "leading BPE segment must prepend metaspace");
    require(tok.decode(ids_plain, true) == "ab", "decode plain failed");
    require(tok.decode(ids_plain, false) == "<|im_start|> ab", "decode keep special failed");

    // Non-special added tokens (<think>/</think>) survive skip_special_tokens=true and suppress
    // metaspace prepend on subsequent segments.
    const auto ids_think = tok.encode("ab<think>ab</think>c", 16, false);
    require(
        ids_think.size() == 5 &&
            ids_think[0] == spec["model"]["vocab"]["\xE2\x96\x81"
                                                   "ab"]
                                .get<int>() &&
            ids_think[1] == think_open && ids_think[2] == spec["model"]["vocab"]["ab"].get<int>() &&
            ids_think[3] == think_close && ids_think[4] == spec["model"]["vocab"]["c"].get<int>(),
        "segments after added tokens must not prepend metaspace");
    require(tok.decode(ids_think, true) == "ab<think>ab</think>c", "decode think failed");

    // Leading space does not double-prepend metaspace.
    const auto ids_space = tok.encode(" ab", 16, false);
    require(ids_space.size() == 1 && ids_space[0] == spec["model"]["vocab"]["\xE2\x96\x81"
                                                                            "ab"]
                                                         .get<int>(),
            "leading space must not double-prepend metaspace");

    // Padding token IDs above tokenizer vocab decode to empty string; out-of-model IDs throw.
    require(tok.decode({total_tok, padded_vocab - 1}, true).empty(),
            "padding rows must decode to empty string");
    require_throws([&] { (void)tok.decode({-1}, true); }, "out of model vocabulary",
                   "negative id must throw");
    require_throws([&] { (void)tok.decode({padded_vocab}, true); }, "out of model vocabulary",
                   "id >= model_vocab_size must throw");

    // Byte fallback round-trip and invalid UTF-8 replacement.
    const auto emoji_ids = tok.encode("\xF0\x9F\x9A\x80", 16, false);
    require(tok.decode(emoji_ids, true) == "\xF0\x9F\x9A\x80", "emoji byte fallback failed");
    const int b_ff = spec["model"]["vocab"]["<0xFF>"].get<int>();
    require(tok.decode({b_ff, b_ff}, true) == "\xEF\xBF\xBD\xEF\xBF\xBD",
            "invalid UTF-8 bytes must map to replacement chars");

    // Budget enforcement.
    require_throws([&] { (void)tok.encode("ab", 0, true); }, "positive", "zero budget must throw");
    require_throws([&] { (void)tok.encode("abc", 2, true); }, "budget", "over budget must throw");

    // JSON duplicate key and NUL checks.
    require_throws([&] { (void)parse_no_duplicates(R"({"a":1,"a":2})"); }, "Repeated",
                   "duplicate key must throw");
    const std::string with_nul = std::string("{\"a\":1}\0", 8);
    require_throws([&] { (void)parse_no_duplicates(with_nul); }, "NUL", "NUL byte must throw");

    // Greedy logits check via production select_next_token: unused padding rows >= vocab_size()
    // cannot be selected even when they carry the highest score.
    const float good[4] = {-1.0f, 3.5f, 3.5f, 2.0f};
    require(greedy_token(good, 4) == 1, "greedy_token tie-breaking must pick lowest index");
    std::vector<float> padded_logits(static_cast<std::size_t>(padded_vocab), -1.0f);
    padded_logits[static_cast<std::size_t>(think_open)] = 4.25f;
    padded_logits[static_cast<std::size_t>(total_tok)] = 999.0f;
    padded_logits[static_cast<std::size_t>(padded_vocab - 1)] = 1000.0f;
    require(select_next_token(padded_logits.data(), padded_vocab, tok.vocab_size()) == think_open,
            "select_next_token must ignore higher-scoring unused padding rows");
    require_throws(
        [&] { (void)select_next_token(padded_logits.data(), padded_vocab, padded_vocab + 1); },
        "vocabulary bound", "tokenizer vocab > model vocab must throw");
    const float bad[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    require_throws([&] { (void)greedy_token(bad, 2); }, "Non-finite", "NaN logits must throw");

    // Reject TemplateProcessing type_id > UINT32_MAX and BOS special_token missing string 'id'.
    Json bad_type_id = spec;
    bad_type_id["post_processor"]["single"][0]["SpecialToken"]["type_id"] =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1ULL;
    require_throws([&] { Tokenizer t(bad_type_id.dump(), padded_vocab, im_start); },
                   "TemplateProcessing", "type_id above UINT32_MAX must throw");
    Json missing_bos_id = spec;
    missing_bos_id["post_processor"]["special_tokens"]["<|im_start|>"].erase("id");
    require_throws([&] { Tokenizer t(missing_bos_id.dump(), padded_vocab, im_start); },
                   "special_tokens", "BOS special_token without string id must throw");

    // Non-normalized added tokens take precedence over overlapping longer normalized tokens.
    Json overlap_spec = spec;
    const int tok_abc = total_tok;
    const int tok_bc = total_tok + 1;
    overlap_spec["added_tokens"].push_back({{"id", tok_abc},
                                            {"content", "abc"},
                                            {"single_word", false},
                                            {"lstrip", false},
                                            {"rstrip", false},
                                            {"normalized", true},
                                            {"special", false}});
    overlap_spec["added_tokens"].push_back({{"id", tok_bc},
                                            {"content", "bc"},
                                            {"single_word", false},
                                            {"lstrip", false},
                                            {"rstrip", false},
                                            {"normalized", false},
                                            {"special", false}});
    Tokenizer overlap_tok(overlap_spec.dump(), padded_vocab, im_start);
    const auto overlap_ids = overlap_tok.encode("abc", 16, false);
    const int meta_a = spec["model"]["vocab"]["\xE2\x96\x81"
                                              "a"]
                           .get<int>();
    require(overlap_ids.size() == 2 && overlap_ids[0] == meta_a && overlap_ids[1] == tok_bc,
            "non-normalized added token must win over overlapping longer normalized token");

    // Reject invalid pair type_id, malformed extra special_tokens, and oversized added tokens.
    Json bad_pair = spec;
    bad_pair["post_processor"]["pair"] = Json::array({
        {{"Sequence",
          {{"id", "A"},
           {"type_id",
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1ULL}}}},
    });
    require_throws([&] { Tokenizer t(bad_pair.dump(), padded_vocab, im_start); },
                   "TemplateProcessing", "pair type_id above UINT32_MAX must throw");
    Json bad_extra_special = spec;
    bad_extra_special["post_processor"]["special_tokens"]["<extra>"] = {
        {"ids", Json::array({1})}, {"tokens", Json::array({"<extra>"})}};
    require_throws([&] { Tokenizer t(bad_extra_special.dump(), padded_vocab, im_start); },
                   "special_tokens", "extra special_tokens entry missing id must throw");
    Json oversized_added = spec;
    oversized_added["added_tokens"].push_back({{"id", total_tok},
                                               {"content", std::string(300, 'x')},
                                               {"single_word", false},
                                               {"lstrip", false},
                                               {"rstrip", false},
                                               {"normalized", false},
                                               {"special", false}});
    require_throws([&] { Tokenizer t(oversized_added.dump(), padded_vocab, im_start); },
                   "byte length", "added token > 256 bytes must throw");

    // Overlapping near-match (repeated 'a' against 'aaa...ab') stays linear via Aho-Corasick.
    Json near_spec = spec;
    const std::string near_pat = std::string(200, 'a') + "b";
    near_spec["added_tokens"].push_back({{"id", total_tok},
                                         {"content", near_pat},
                                         {"single_word", false},
                                         {"lstrip", false},
                                         {"rstrip", false},
                                         {"normalized", false},
                                         {"special", false}});
    Tokenizer near_tok(near_spec.dump(), padded_vocab, im_start);
    const std::string near_input = std::string(4000, 'a') + "b";
    const auto near_ids = near_tok.encode(near_input, 4096, false);
    require(!near_ids.empty() && near_ids.back() == total_tok,
            "Aho-Corasick matcher must match overlapping near-match suffix cleanly");

    // Large added-token matcher handles a mostly unmatched prompt without quadratic blowup.
    Json large_spec = spec;
    int next_extra = total_tok;
    for (int i = 0; i < 2000; ++i) {
        large_spec["added_tokens"].push_back({{"id", next_extra++},
                                              {"content", "<extra_tok_" + std::to_string(i) + ">"},
                                              {"single_word", false},
                                              {"lstrip", false},
                                              {"rstrip", false},
                                              {"normalized", (i % 2) == 0},
                                              {"special", false}});
    }
    Tokenizer large_tok(large_spec.dump(), next_extra + 8, im_start);
    std::string long_unmatched;
    long_unmatched.reserve(8192);
    for (int i = 0; i < 2000; ++i)
        long_unmatched.append("ab ");
    long_unmatched.append("<extra_tok_1999>");
    const auto large_ids = large_tok.encode(long_unmatched, 4096, false);
    require(!large_ids.empty() && large_ids.back() == next_extra - 1,
            "large added-token matcher must match final added token accurately");

    Json signed_byte_spec = spec;
    const int signed_plus_id = total_tok;
    const int lower_hex_id = total_tok + 1;
    const int signed_minus_id = total_tok + 2;
    signed_byte_spec["added_tokens"].push_back({{"id", signed_plus_id},
                                                {"content", "<0x+A>"},
                                                {"single_word", false},
                                                {"lstrip", false},
                                                {"rstrip", false},
                                                {"normalized", false},
                                                {"special", false}});
    signed_byte_spec["added_tokens"].push_back({{"id", lower_hex_id},
                                                {"content", "<0x0a>"},
                                                {"single_word", false},
                                                {"lstrip", false},
                                                {"rstrip", false},
                                                {"normalized", false},
                                                {"special", false}});
    signed_byte_spec["added_tokens"].push_back({{"id", signed_minus_id},
                                                {"content", "<0x-A>"},
                                                {"single_word", false},
                                                {"lstrip", false},
                                                {"rstrip", false},
                                                {"normalized", false},
                                                {"special", false}});
    Tokenizer signed_tok(signed_byte_spec.dump(), total_tok + 4, im_start);
    require(signed_tok.decode({3 + 0x0A}, true) == "\n", "<0x0A> must decode to newline");
    require(signed_tok.decode({signed_plus_id}, true) == "\n", "<0x+A> must decode to newline");
    require(signed_tok.decode({lower_hex_id}, true) == "\n", "<0x0a> must decode to newline");
    require(signed_tok.decode({signed_minus_id}, true) == "<0x-A>",
            "<0x-A> must remain literal text");
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Could not open " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int run_bridge(const std::string& tok_path, const std::string& cases_path) {
    const std::string tok_json = read_file(tok_path);
    const Json cases = Json::parse(read_file(cases_path));
    const auto vocab_size = cases.at("vocab_size").get<std::int32_t>();
    const auto bos_id = cases.at("bos_token_id").get<std::int32_t>();
    Tokenizer tok(tok_json, vocab_size, bos_id);

    Json enc_out = Json::array();
    for (const auto& text_val : cases.at("encode")) {
        const auto text = text_val.get<std::string>();
        enc_out.push_back(Json{
            {"with_special", tok.encode(text, 4096, true)},
            {"without_special", tok.encode(text, 4096, false)},
        });
    }
    Json dec_out = Json::array();
    for (const auto& id_list : cases.at("decode")) {
        const auto ids = id_list.get<std::vector<std::int32_t>>();
        dec_out.push_back(Json{
            {"skip", tok.decode(ids, true)},
            {"keep", tok.decode(ids, false)},
        });
    }
    std::cout << Json{{"encode", enc_out}, {"decode", dec_out}}.dump() << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--bridge")
            return run_bridge(argv[2], argv[3]);
        if (argc == 1) {
            run_unit_tests();
            return 0;
        }
        std::cerr << "Usage: " << argv[0] << " [--bridge TOKENIZER_JSON CASES_JSON]\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "test_nanbeige_tokenizer error: " << error.what() << '\n';
        return 1;
    }
}
