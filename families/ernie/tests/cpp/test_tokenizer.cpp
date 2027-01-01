/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trtmc::ernie::WordPieceTokenizer;

void require(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <class Fn>
void require_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(msg);
}

nlohmann::json base_tokenizer_json() {
    return {
        {"version", "1.0"},
        {"added_tokens",
         {
             {{"id", 0},
              {"content", "[PAD]"},
              {"single_word", false},
              {"lstrip", false},
              {"rstrip", false},
              {"normalized", false},
              {"special", true}},
             {{"id", 1},
              {"content", "[CLS]"},
              {"single_word", false},
              {"lstrip", false},
              {"rstrip", false},
              {"normalized", false},
              {"special", true}},
             {{"id", 2},
              {"content", "[SEP]"},
              {"single_word", false},
              {"lstrip", false},
              {"rstrip", false},
              {"normalized", false},
              {"special", true}},
             {{"id", 3},
              {"content", "[MASK]"},
              {"single_word", false},
              {"lstrip", false},
              {"rstrip", false},
              {"normalized", false},
              {"special", true}},
             {{"id", 39979},
              {"content", "[UNK]"},
              {"single_word", false},
              {"lstrip", false},
              {"rstrip", false},
              {"normalized", false},
              {"special", true}},
         }},
        {"normalizer",
         {{"type", "BertNormalizer"},
          {"clean_text", true},
          {"handle_chinese_chars", true},
          {"strip_accents", nullptr},
          {"lowercase", true}}},
        {"pre_tokenizer", {{"type", "BertPreTokenizer"}}},
        {"post_processor",
         {{"type", "TemplateProcessing"},
          {"single",
           {{{"SpecialToken", {{"id", "[CLS]"}, {"type_id", 0}}}},
            {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
            {{"SpecialToken", {{"id", "[SEP]"}, {"type_id", 0}}}}}},
          {"special_tokens",
           {{"[CLS]", {{"id", "[CLS]"}, {"ids", {1}}, {"tokens", {"[CLS]"}}}},
            {"[SEP]", {{"id", "[SEP]"}, {"ids", {2}}, {"tokens", {"[SEP]"}}}}}}}},
        {"model",
         {{"type", "WordPiece"},
          {"unk_token", "[UNK]"},
          {"continuing_subword_prefix", "##"},
          {"max_input_chars_per_word", 10},
          {"vocab", {{"[PAD]", 0},    {"[CLS]", 1}, {"[SEP]", 2}, {"[MASK]", 3},    {"你", 10},
                     {"好", 11},      {"世", 12},   {"界", 13},   {"cafe", 20},     {"play", 21},
                     {"##ing", 22},   {"!", 23},    {"i", 24},    {"istanbul", 25}, {"hello", 26},
                     {"world", 27},   {"a", 28},    {"##a", 29},  {"豈", 30},       {"{", 12085},
                     {"[UNK]", 39979}}}}},
    };
}

std::shared_ptr<const WordPieceTokenizer> load_json(const nlohmann::json& j,
                                                    std::int32_t vocab_size = 40000) {
    const auto text = j.dump();
    return WordPieceTokenizer::load(text.data(), text.size(), vocab_size);
}

void test_ascii_normalizer_options() {
    auto data = base_tokenizer_json();
    for (int cp = 0; cp < 128; ++cp)
        data["model"]["vocab"][std::string(1, static_cast<char>(cp))] = 1000 + cp;

    for (const bool clean : {false, true}) {
        for (const bool chinese : {false, true}) {
            for (const bool lower : {false, true}) {
                for (const bool strip : {false, true}) {
                    data["normalizer"]["clean_text"] = clean;
                    data["normalizer"]["handle_chinese_chars"] = chinese;
                    data["normalizer"]["lowercase"] = lower;
                    data["normalizer"]["strip_accents"] = strip;
                    const auto tok = load_json(data);
                    for (int cp = 0; cp < 128; ++cp) {
                        const bool whitespace = cp == ' ' || (cp >= '\t' && cp <= '\r');
                        const bool dropped = clean && (cp < 32 || cp == 127);
                        std::vector<std::int32_t> expected{1};
                        if (!whitespace && !dropped) {
                            const int normalized = lower && cp >= 'A' && cp <= 'Z' ? cp + 32 : cp;
                            expected.push_back(1000 + normalized);
                        }
                        expected.push_back(2);
                        require(tok->encode(std::string(1, static_cast<char>(cp)), 3) == expected,
                                "ASCII scalar must respect all normalizer options");
                    }
                }
            }
        }
    }
}

void test_basic_cjk_subwords_and_specials() {
    auto tok = load_json(base_tokenizer_json());
    require(tok->cls_token_id() == 1 && tok->sep_token_id() == 2 && tok->unk_token_id() == 39979,
            "special token ids must match");

    require(tok->encode("", 16) == std::vector<std::int32_t>({1, 2}),
            "empty text must frame [CLS] [SEP]");
    require(tok->encode("你好世界!", 16) == std::vector<std::int32_t>({1, 10, 11, 12, 13, 23, 2}),
            "CJK chars must split individually and keep punctuation");
    require(tok->encode("Café PLAYING!", 16) == std::vector<std::int32_t>({1, 20, 21, 22, 23, 2}),
            "accents, case, and ## subwords must match");
    require(tok->encode("İ İstanbul", 16) == std::vector<std::int32_t>({1, 24, 25, 2}),
            "Turkish dotted I must lowercase and strip combining dot");
    require(tok->encode("Ǎ", 16) == std::vector<std::int32_t>({1, 28, 2}),
            "Unicode Pinyin A-caron must lowercase and strip accents to a");
    // U+F900 (CJK Compatibility Ideograph) decomposes via NFD to U+8C48 (豈).
    require(tok->encode("\xef\xa4\x80", 16) == std::vector<std::int32_t>({1, 30, 2}),
            "CJK compatibility ideograph U+F900 must NFD-decompose to U+8C48");
    // U+2B820 stays attached to surrounding letters (not CJK in tokenizers 0.22.2),
    // while U+2B920 is split as a CJK character.
    require(tok->encode("a\xf0\xab\xa0\xa0"
                        "a",
                        16) == std::vector<std::int32_t>({1, 39979, 2}),
            "U+2B820 must not split surrounding letters");
    require(tok->encode("a\xf0\xab\xa4\xa0"
                        "a",
                        16) == std::vector<std::int32_t>({1, 28, 39979, 28, 2}),
            "U+2B920 must split as CJK around surrounding letters");
    require(tok->encode("hello\tworld\n\r\xe2\x80\x8b\xef\xbb\xbf{", 16) ==
                std::vector<std::int32_t>({1, 26, 27, 12085, 2}),
            "clean_text must convert whitespace and drop control chars; sparse id 12085 works");
    require(tok->encode("hello\xe2\x80\xa8world\xe2\x80\xa9"
                        "cafe",
                        16) == std::vector<std::int32_t>({1, 26, 27, 20, 2}),
            "Unicode U+2028/U+2029 separators must split tokens");
    require(tok->encode("你好 [MASK] [CLS]", 16) == std::vector<std::int32_t>({1, 10, 11, 3, 1, 2}),
            "raw added special tokens must bypass normalization");
    // Added-only raw token uses sequential ID from base vocab count and stays out of base WordPiece
    // vocab.
    auto with_added_only = base_tokenizer_json();
    with_added_only["model"]["vocab"] = {
        {"[PAD]", 0}, {"[CLS]", 1}, {"[SEP]", 2}, {"[MASK]", 3}, {"[UNK]", 4}};
    with_added_only["added_tokens"][4]["id"] = 4;
    const auto base_vocab_count =
        static_cast<std::int32_t>(with_added_only["model"]["vocab"].size());
    with_added_only["added_tokens"].push_back({{"id", base_vocab_count},
                                               {"content", "foo"},
                                               {"single_word", false},
                                               {"lstrip", false},
                                               {"rstrip", false},
                                               {"normalized", false},
                                               {"special", false}});
    auto added_tok = load_json(with_added_only);
    require(added_tok->encode("foo", 16) == std::vector<std::int32_t>({1, base_vocab_count, 2}),
            "exact added-only token must match raw input");
    require(added_tok->encode("FOO", 16) == std::vector<std::int32_t>({1, 4, 2}),
            "added-only raw token must not match normalized base WordPiece input");
    auto bad_added_id = base_tokenizer_json();
    bad_added_id["added_tokens"].push_back({{"id", 50},
                                            {"content", "foo"},
                                            {"single_word", false},
                                            {"lstrip", false},
                                            {"rstrip", false},
                                            {"normalized", false},
                                            {"special", false}});
    require_throws([&] { (void)load_json(bad_added_id); },
                   "added-only token with non-sequential id must fail");
    auto multi_op = base_tokenizer_json();
    multi_op["post_processor"]["single"][0]["Sequence"] = {{"id", "A"}, {"type_id", 0}};
    require_throws([&] { (void)load_json(multi_op); },
                   "template item with multiple operations must fail");
    require(tok->encode("abcdefghijk", 16) == std::vector<std::int32_t>({1, 39979, 2}),
            "word exceeding max_input_chars_per_word must map to [UNK]");
    require(tok->encode("unknownword", 16) == std::vector<std::int32_t>({1, 39979, 2}),
            "unmatched word must map to [UNK]");
}

void test_capacity_and_malformed_utf8() {
    auto tok = load_json(base_tokenizer_json());
    // "你好" -> [CLS, 10, 11, SEP] = 4 tokens.
    require(tok->encode("你好", 4).size() == 4, "exact max_tokens boundary must succeed");
    require_throws([&] { (void)tok->encode("你好", 3); }, "input exceeding max_tokens must throw");
    // "aaa" splits into ["a", "##a", "##a"] -> 5 tokens with [CLS]/[SEP]; budget 4 must throw
    // early.
    require(tok->encode("aaa", 5) == std::vector<std::int32_t>({1, 28, 29, 29, 2}),
            "multi-subword word at exact budget must succeed");
    require_throws([&] { (void)tok->encode("aaa", 4); },
                   "multi-subword word exceeding budget must throw");
    // "aaab" collapses to a single [UNK] (3 tokens total) and must fit budget 4.
    require(tok->encode("aaab", 4) == std::vector<std::int32_t>({1, 39979, 2}),
            "unmatched multi-subword word must collapse to single [UNK] before budget check");
    require_throws([&] { (void)tok->encode("", 1); }, "max_tokens < 2 must throw");

    const std::string truncated_2byte("\xC3", 1);
    const std::string bad_continuation("\xE4\xBD\x20", 3);
    const std::string overlong("\xC0\xAF", 2);
    const std::string surrogate("\xED\xA0\x80", 3);
    for (const auto& bad : {truncated_2byte, bad_continuation, overlong, surrogate}) {
        require_throws([&] { (void)tok->encode(bad, 16); }, "malformed UTF-8 must throw");
    }
}

void test_validation_rejects_bad_tokenizer_json() {
    auto bert_pp = base_tokenizer_json();
    bert_pp["post_processor"] = {
        {"type", "BertProcessing"}, {"cls", {"[CLS]", 1}}, {"sep", {"[SEP]", 2}}};
    auto tok = load_json(bert_pp);
    require(tok->cls_token_id() == 1 && tok->sep_token_id() == 2,
            "BertProcessing post_processor must load");

    auto dup_id = base_tokenizer_json();
    dup_id["model"]["vocab"]["dup"] = 20;
    require_throws([&] { (void)load_json(dup_id); }, "duplicate vocab id must fail");

    auto oob_id = base_tokenizer_json();
    oob_id["model"]["vocab"]["big"] = 40000;
    require_throws([&] { (void)load_json(oob_id); }, "out-of-range vocab id must fail");

    auto float_id = base_tokenizer_json();
    float_id["model"]["vocab"]["flt"] = 5.5;
    require_throws([&] { (void)load_json(float_id); }, "float vocab id must fail");

    auto bad_ver = base_tokenizer_json();
    bad_ver["version"] = "2.0";
    require_throws([&] { (void)load_json(bad_ver); }, "unsupported version must fail");

    auto bad_flag = base_tokenizer_json();
    bad_flag["added_tokens"][0]["lstrip"] = true;
    require_throws([&] { (void)load_json(bad_flag); }, "lstrip=true must fail");

    auto norm_added = base_tokenizer_json();
    norm_added["added_tokens"][0]["normalized"] = true;
    require_throws([&] { (void)load_json(norm_added); }, "normalized=true added token must fail");

    auto huge_word_limit = base_tokenizer_json();
    huge_word_limit["model"]["max_input_chars_per_word"] = 1025;
    require_throws([&] { (void)load_json(huge_word_limit); },
                   "max_input_chars_per_word > 1024 must fail");

    auto added_only_unk = base_tokenizer_json();
    added_only_unk["model"]["vocab"] = {{"[PAD]", 0}, {"[CLS]", 1}, {"[SEP]", 2}, {"[MASK]", 3}};
    added_only_unk["added_tokens"][4]["id"] = 4;
    bool caught_missing_unk = false;
    try {
        (void)load_json(added_only_unk);
    } catch (const std::invalid_argument& ex) {
        caught_missing_unk =
            std::string(ex.what()).find("unk_token is missing from vocab") != std::string::npos;
    }
    require(caught_missing_unk, "added-only unk_token must fail with missing-unk error");

    const std::string dup_key_json = R"({"version":"1.0","version":"1.0"})";
    bool caught_dup_key = false;
    try {
        (void)WordPieceTokenizer::load(dup_key_json.data(), dup_key_json.size(), 40000);
    } catch (const std::invalid_argument& ex) {
        caught_dup_key = std::string(ex.what()).find("duplicate key") != std::string::npos;
    }
    require(caught_dup_key, "duplicate JSON keys in tokenizer.json must be rejected");
}

} // namespace

int main() {
    try {
        test_ascii_normalizer_options();
        test_basic_cjk_subwords_and_specials();
        test_capacity_and_malformed_utf8();
        test_validation_rejects_bad_tokenizer_json();
    } catch (const std::exception& ex) {
        std::cerr << "test_ernie_tokenizer failed: " << ex.what() << '\n';
        return 1;
    }
    std::cout << "test_ernie_tokenizer passed\n";
    return 0;
}
