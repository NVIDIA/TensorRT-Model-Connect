/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roc_bert/runtime/tokenizer.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using trtmc::roc_bert::RoCBertTokenizer;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* label, const char* substr = nullptr) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception& ex) {
        threw = true;
        if (substr != nullptr && std::string(ex.what()).find(substr) == std::string::npos) {
            std::cerr << "FAIL (" << label << "): unexpected message: " << ex.what() << '\n';
            std::exit(1);
        }
    }
    check(threw, label);
}

nlohmann::json valid_tokenizer_json() {
    std::string line_sep;
    line_sep.push_back(static_cast<char>(0xE2));
    line_sep.push_back(static_cast<char>(0x80));
    line_sep.push_back(static_cast<char>(0xA8));

    const std::string cjk_li = "\xE9\xBB\x8E";           // U+9ECE
    const std::string cjk_xi = "\xE7\xB3\xBB";           // U+7CFB
    const std::string cjk_guo = "\xE5\x9B\xBD";          // U+56FD
    const std::string cjk_qi = "\xE8\xB1\x88";           // U+8C48 (NFC of U+F900)
    const std::string cjk_extf = "\xF0\xAB\xA0\xA0";     // U+2B820 (CJK Ext-E start)
    const std::string greek_os = "\xCE\xBF\xCF\x82";     // lowercase of ΟΣ
    const std::string greek_os_mid = "\xCE\xBF\xCF\x83"; // lowercase before apostrophe + Σ
    const std::string greek_s_end = "\xCF\x82";

    return {
        {"version", 1},
        {"vocab",
         {
             "[PAD]",      "[UNK]",     "[CLS]", "[SEP]",   "[MASK]", "ba",     cjk_li,   cjk_xi,
             cjk_guo,      "cafe",      "i",     ".",       "'",      cjk_qi,   cjk_extf, greek_os,
             greek_os_mid, greek_s_end, "un",    "##known", "[KEEP]", line_sep,
         }},
        {"word_shape",
         {
             {"", 0},
             {"[PAD]", 0},
             {"[UNK]", 2},
             {"[MASK]", 1},
             {"ba", 3},
             {cjk_li, 4},
             {cjk_xi, 5},
             {cjk_guo, 6},
             {"cafe", 7},
             {"##known", 8},
             {"[KEEP]", 9},
         }},
        {"word_pronunciation",
         {
             {"", 0},
             {"[PAD]", 0},
             {"[UNK]", 2},
             {"[MASK]", 1},
             {"ba", 4},
             {cjk_li, 5},
             {cjk_xi, 6},
             {cjk_guo, 7},
             {"cafe", 8},
             {"##known", 9},
             {"[KEEP]", 3},
         }},
        {"do_basic_tokenize", true},
        {"do_lower_case", true},
        {"tokenize_chinese_chars", true},
        {"strip_accents", nullptr},
        {"special_tokens", {"[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]"}},
        {"never_split", {"[KEEP]"}},
        {"pad_token_id", 0},
        {"unk_token_id", 1},
        {"cls_token_id", 2},
        {"sep_token_id", 3},
        {"mask_token_id", 4},
        {"shape_unk_id", 2},
        {"pronunciation_unk_id", 2},
        {"shape_vocab_size", 12},
        {"pronunciation_vocab_size", 12},
    };
}

std::shared_ptr<const RoCBertTokenizer> load_from_json(const nlohmann::json& j) {
    const auto dumped = j.dump();
    return RoCBertTokenizer::load(dumped.data(), dumped.size(), 22, 12, 12);
}

void test_multimodal_framing_and_special_tokens() {
    const auto tok = load_from_json(valid_tokenizer_json());
    const std::string prompt = "ba\xE9\xBB\x8E\xE7\xB3\xBB[MASK]\xE5\x9B\xBD";
    const auto out = tok->encode(prompt, 32);

    const std::vector<std::int32_t> expected_ids{2, 5, 6, 7, 4, 8, 3};
    const std::vector<std::int32_t> expected_shapes{2, 3, 4, 5, 1, 6, 2};
    const std::vector<std::int32_t> expected_prons{2, 4, 5, 6, 1, 7, 2};
    const std::vector<std::int32_t> expected_mask(7, 1);
    check(out.input_ids == expected_ids, "multimodal input_ids");
    check(out.input_shape_ids == expected_shapes, "multimodal input_shape_ids");
    check(out.input_pronunciation_ids == expected_prons, "multimodal input_pronunciation_ids");
    check(out.attention_mask == expected_mask, "multimodal attention_mask");
    check(out.has_aux_ids == 1, "text encode sets has_aux_ids=1");

    const auto adj = tok->encode("ba[MASK][MASK]", 32);
    check(adj.input_ids == std::vector<std::int32_t>{2, 5, 4, 4, 3},
          "adjacent special tokens [MASK][MASK]");
}

void test_unicode_edge_cases() {
    const auto tok = load_from_json(valid_tokenizer_json());

    const std::string s1 = "Caf\xC3\xA9"
                           "\xCD\xB8"
                           "\xE2\x80\xA8"
                           "\xC4\xB0";
    const auto r1 = tok->encode(s1, 32);
    check(r1.input_ids == std::vector<std::int32_t>{2, 9, 10, 3},
          "Cafe + U+0378 + U+2028 + U+0130");

    const std::string s2 = "ba\xEF\xA4\x80\xF0\xAB\xA0\xA0";
    const auto r2 = tok->encode(s2, 32);
    check(r2.input_ids == std::vector<std::int32_t>{2, 5, 13, 14, 3},
          "CJK compat NFC + Ext-E 0x2B820");

    const std::string s3 = "\xCE\x9F\xCE\xA3 \xCE\x9F\xCE\xA3'\xCE\xA3";
    const auto r3 = tok->encode(s3, 32);
    check(r3.input_ids == std::vector<std::int32_t>{2, 15, 16, 12, 17, 3}, "Greek Final_Sigma");

    const std::string long_word(101, 'a');
    const std::string s4 = "unknown [KEEP] " + long_word;
    const auto r4 = tok->encode(s4, 32);
    check(r4.input_ids == std::vector<std::int32_t>{2, 18, 19, 20, 1, 3},
          "WordPiece + never_split + >100 char UNK");
    check(r4.input_shape_ids == std::vector<std::int32_t>{2, 2, 8, 9, 2, 2},
          "subword & never_split shape ids");
}

void test_validation_and_bounds() {
    const auto tok = load_from_json(valid_tokenizer_json());

    // Incremental token budget enforcement stops immediately at the budget boundary (2 body tokens
    // when max_tokens=4) without tokenizing the remaining pieces.
    std::size_t emitted = 999999;
    expect_throws([&] { (void)tok->encode(std::string(10000, '.'), 4, &emitted); },
                  "incremental punctuation budget", "exceeds");
    check(emitted == 2, "punctuation scan stopped right at 2 body tokens");

    std::string many_masks;
    many_masks.reserve(6 * 2000 + 200000);
    for (int i = 0; i < 2000; ++i)
        many_masks += "[MASK]";
    many_masks.append(200000, 'x');
    emitted = 999999;
    expect_throws([&] { (void)tok->encode(many_masks, 8, &emitted); },
                  "linear special-token scan budget", "exceeds");
    check(emitted == 6, "special-token scan stopped right at 6 body tokens");

    expect_throws([&] { (void)tok->encode(std::string(16 * 1024 * 1024 + 1, 'a'), 32); },
                  "oversized input byte bound", "16 MiB");
    auto non_basic_json = valid_tokenizer_json();
    non_basic_json["do_basic_tokenize"] = false;
    const auto non_basic_tok = load_from_json(non_basic_json);
    std::string many_words;
    many_words.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_words += "ba ";
    emitted = 999999;
    expect_throws([&] { (void)non_basic_tok->encode(many_words, 4, &emitted); },
                  "incremental non-basic whitespace budget", "exceeds");
    check(emitted == 2, "non-basic whitespace scan stopped right at 2 body tokens");
    expect_throws([&] { (void)tok->encode("ba", 1); }, "max_tokens < 2", "at least 2");

    // Repeated-prefix and overlapping special tokens ("[ABCD]" vs "BC"):
    // 1) "[ABCX" invalidates "[ABCD]" at 'X' without crashing while matching inner "BC" ->
    //    ["[A"->UNK, "BC"->4, "x"->UNK].
    // 2) "[ABCD]ba" prefers earlier/longer "[ABCD]" (0) over inner "BC" (4) -> [0, 5].
    auto overlap_json = valid_tokenizer_json();
    overlap_json["vocab"][0] = "[ABCD]";
    overlap_json["vocab"][4] = "BC";
    overlap_json["word_shape"].erase("[PAD]");
    overlap_json["word_shape"].erase("[MASK]");
    overlap_json["word_shape"]["[ABCD]"] = 0;
    overlap_json["word_shape"]["BC"] = 1;
    overlap_json["word_pronunciation"].erase("[PAD]");
    overlap_json["word_pronunciation"].erase("[MASK]");
    overlap_json["word_pronunciation"]["[ABCD]"] = 0;
    overlap_json["word_pronunciation"]["BC"] = 1;
    overlap_json["special_tokens"] = {"[UNK]", "[SEP]", "[ABCD]", "[CLS]", "BC"};
    const auto overlap_tok = load_from_json(overlap_json);
    const auto ov1 = overlap_tok->encode("[ABCX", 16);
    check(ov1.input_ids == std::vector<std::int32_t>{2, 1, 1, 4, 1, 3},
          "invalidated outer special falls back cleanly to inner BC");
    const auto ov2 = overlap_tok->encode("[ABCD]ba", 16);
    check(ov2.input_ids == std::vector<std::int32_t>{2, 0, 5, 3},
          "outer special [ABCD] beats inner BC and preserves trailing text");

    // Special-token list omitting [MASK] role token is rejected.
    auto missing_mask_special = valid_tokenizer_json();
    missing_mask_special["special_tokens"] = {"[UNK]", "[SEP]", "[PAD]", "[CLS]"};
    expect_throws([&] { (void)load_from_json(missing_mask_special); },
                  "special_tokens omitting mask rejected", "special_tokens");

    // Malformed UTF-8 rejected with expected diagnostics.
    expect_throws([&] { (void)tok->encode(std::string("\xC0\xAF", 2), 16); }, "overlong UTF-8",
                  "not valid UTF-8");
    expect_throws([&] { (void)tok->encode(std::string("\xED\xA0\x80", 3), 16); }, "UTF-8 surrogate",
                  "invalid Unicode scalar");
    expect_throws([&] { (void)tok->encode(std::string("\xE4\xB8", 2), 16); }, "truncated UTF-8",
                  "truncated UTF-8");

    // Raw NUL byte in tokenizer.json rejected.
    auto dumped = valid_tokenizer_json().dump();
    dumped.push_back('\0');
    expect_throws([&] { (void)RoCBertTokenizer::load(dumped.data(), dumped.size(), 22, 12, 12); },
                  "raw NUL in tokenizer.json", "NUL");

    // Inject duplicate key into otherwise complete valid JSON so standard json::parse would pass.
    std::string dup_valid = valid_tokenizer_json().dump();
    check(dup_valid.back() == '}', "json ends with brace");
    dup_valid.pop_back();
    dup_valid += ",\"version\":1}";
    expect_throws(
        [&] { (void)RoCBertTokenizer::load(dup_valid.data(), dup_valid.size(), 22, 12, 12); },
        "duplicate key in otherwise valid tokenizer.json", "duplicate key");

    // Out-of-range shape id rejected.
    auto bad_shape = valid_tokenizer_json();
    bad_shape["word_shape"]["ba"] = 12;
    expect_throws([&] { (void)load_from_json(bad_shape); }, "out-of-range shape id",
                  "out-of-range");

    // Float id rejected (no truncation).
    auto float_id = valid_tokenizer_json();
    float_id["pad_token_id"] = 0.5;
    expect_throws([&] { (void)load_from_json(float_id); }, "float pad_token_id",
                  "requires integer");
}

} // namespace

int main() {
    test_multimodal_framing_and_special_tokens();
    test_unicode_edge_cases();
    test_validation_and_bounds();
    return 0;
}
