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
    const std::string s3_dots = "\xCE\x9F\xCE\xA3..\xCE\xA3"; // ΟΣ..Σ -> οσ, ., ., ς
    const auto r3_dots = tok->encode(s3_dots, 32);
    check(r3_dots.input_ids == std::vector<std::int32_t>{2, 16, 11, 11, 17, 3},
          "Greek Final_Sigma across Case_Ignorable '..' (ΟΣ..Σ)");
    const std::string s3_mixed = "ba..\xCE\xA3"; // ba..Σ -> ba, ., ., ς (not σ)
    const auto r3_mixed = tok->encode(s3_mixed, 32);
    check(r3_mixed.input_ids == std::vector<std::int32_t>{2, 5, 11, 11, 17, 3},
          "Mixed-script Final_Sigma across Case_Ignorable '..' (ba..Σ -> ς)");

    const std::string long_word(101, 'a');
    const std::string s4 = "unknown [KEEP] " + long_word;
    const auto r4 = tok->encode(s4, 32);
    check(r4.input_ids == std::vector<std::int32_t>{2, 18, 19, 20, 1, 3},
          "WordPiece + never_split + >100 char UNK");
    check(r4.input_shape_ids == std::vector<std::int32_t>{2, 2, 8, 9, 2, 2},
          "subword & never_split shape ids");

    // Unicode 15.0 reference assignment: U+2FFC (added in Unicode 15.1) is treated as unassigned Cn
    // and dropped, whereas U+1F6DC (added in Unicode 15.0) and U+2FFB (Unicode 3.0) survive.
    const auto u151_only = tok->encode("\xE2\xBF\xBC", 32); // U+2FFC (Unicode 15.1)
    check(u151_only.input_ids == std::vector<std::int32_t>{2, 3},
          "U+2FFC dropped as unassigned under Unicode 15.0 reference contract");
    const auto u150_assigned = tok->encode("\xF0\x9F\x9B\x9C", 32); // U+1F6DC (Unicode 15.0)
    check(u150_assigned.input_ids == std::vector<std::int32_t>{2, 1, 3},
          "U+1F6DC (assigned in Unicode 15.0) survives text cleaning");
    const auto u30_assigned = tok->encode("\xE2\xBF\xBB", 32); // U+2FFB (Unicode 3.0)
    check(u30_assigned.input_ids == std::vector<std::int32_t>{2, 1, 3},
          "U+2FFB preserved as assigned symbol under Unicode 15.0 reference contract");

    // Unassigned codepoint inside a CJK block (`U+FA6E`) is dropped by `_clean_text` BEFORE CJK
    // splitting so `"b\uFA6Ea"` stays a single `"ba"` token (token 5, shape 3, pron 4).
    const auto unassigned_cjk = tok->encode("b\xEF\xA9\xAE"
                                            "a",
                                            32);
    check(unassigned_cjk.input_ids == std::vector<std::int32_t>{2, 5, 3} &&
              unassigned_cjk.input_shape_ids == std::vector<std::int32_t>{2, 3, 2} &&
              unassigned_cjk.input_pronunciation_ids == std::vector<std::int32_t>{2, 4, 2},
          "b+U+FA6E+a cleans U+FA6E before CJK splitting into single 'ba'");

    // U+1171E (`\xF0\x91\x9C\x9E`, Unicode 15.0 `Mn`, Unicode 16.0 `Mc`): stripped when accent
    // stripping is enabled -> framing tokens only `[2, 3]`, retained when disabled -> `[2, 1, 3]`.
    const auto u1171e_stripped = tok->encode("\xF0\x91\x9C\x9E", 32);
    check(u1171e_stripped.input_ids == std::vector<std::int32_t>{2, 3},
          "U+1171E stripped as Mn under Unicode 15.0 contract when strip_accents is enabled");
    auto u1171e_keep_json = valid_tokenizer_json();
    u1171e_keep_json["strip_accents"] = false;
    const auto u1171e_keep_tok = load_from_json(u1171e_keep_json);
    const auto u1171e_kept = u1171e_keep_tok->encode("\xF0\x91\x9C\x9E", 32);
    check(u1171e_kept.input_ids == std::vector<std::int32_t>{2, 1, 3},
          "U+1171E retained as [UNK] body token when strip_accents=false");
}

void test_validation_and_bounds() {
    const auto tok = load_from_json(valid_tokenizer_json());

    // Incremental token budget enforcement stops immediately on the first over-budget piece attempt
    // AND bounds actual Trie byte scanning from byte 0 across punctuation,
    // leading-word+punctuation, CJK, special tokens, and non-basic whitespace.
    std::size_t processed = 999999;
    std::size_t scanned_bytes = 999999;
    expect_throws(
        [&] { (void)tok->encode(std::string(10000, '.'), 4, &processed, &scanned_bytes); },
        "incremental punctuation budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 4,
          "punctuation scan stopped within 4 Trie bytes / 3 piece attempts");

    // Punctuation run followed by 100,000 discarded control characters stops immediately on the 4th
    // punctuation starter without scanning the discarded suffix (`scanned_bytes == 4`).
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws(
        [&] {
            (void)tok->encode("...." + std::string(100000, '\x01'), 4, &processed, &scanned_bytes);
        },
        "punctuation + long discarded control suffix budget", "exceeds");
    check(processed == 3 && scanned_bytes == 4,
          "punctuation + control suffix stopped at byte 4 without lookahead into suffix");

    processed = 999999;
    scanned_bytes = 999999;
    expect_throws(
        [&] { (void)tok->encode("ba" + std::string(10000, '.'), 4, &processed, &scanned_bytes); },
        "leading-word + punctuation budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 6,
          "leading-word + punctuation scan stopped within 6 Trie bytes / 3 piece attempts");

    // Three dots fit in `max_tokens=5` (3 body slots -> `[2, 11, 11, 11, 3]`), while `"..."`
    // followed by a long word (`10,000` `'a'`s) rechecks the budget as soon as the first `'a'`
    // unit raises `min_pieces` to 4 (`scanned_bytes <= 6`).
    const auto three_dots_fit = tok->encode("...", 5);
    check(three_dots_fit.input_ids == std::vector<std::int32_t>{2, 11, 11, 11, 3},
          "three dots fit within max_tokens=5 (three body slots)");
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws(
        [&] { (void)tok->encode("..." + std::string(10000, 'a'), 5, &processed, &scanned_bytes); },
        "trailing-word after punctuation raises lower bound", "exceeds");
    check(processed == 4 && scanned_bytes <= 6,
          "'...aaaa...' scan stopped within 6 Trie bytes when trailing word raised lower bound");

    // Protected `never_split` token `"≠≠≠a"` (whose accent-stripped counter form is `"===a"`, 3 `=`
    // punctuation marks + `'a'`) is NOT rejected by the lower-bound guard and emits `[2, 20, 3]`.
    auto prot_neq_json = valid_tokenizer_json();
    prot_neq_json["vocab"][20] = "\xE2\x89\xA0\xE2\x89\xA0\xE2\x89\xA0"
                                 "a";
    prot_neq_json["never_split"] = nlohmann::json::array({"\xE2\x89\xA0\xE2\x89\xA0\xE2\x89\xA0"
                                                          "a"});
    prot_neq_json["word_shape"].erase("[KEEP]");
    prot_neq_json["word_shape"]["\xE2\x89\xA0\xE2\x89\xA0\xE2\x89\xA0"
                                "a"] = 9;
    prot_neq_json["word_pronunciation"].erase("[KEEP]");
    prot_neq_json["word_pronunciation"]["\xE2\x89\xA0\xE2\x89\xA0\xE2\x89\xA0"
                                        "a"] = 9;
    const auto prot_neq_tok = load_from_json(prot_neq_json);
    const auto prot_neq_res = prot_neq_tok->encode("\xE2\x89\xA0\xE2\x89\xA0\xE2\x89\xA0"
                                                   "a",
                                                   5);
    check(prot_neq_res.input_ids == std::vector<std::int32_t>{2, 20, 3},
          "protected never_split '≠≠≠a' preserved across lower-bound guard at max_tokens=5");

    // Zero-remaining-budget word without punctuation (`"ba "` + 10,000 `'a'`s at `max_tokens=3`,
    // `max_body_tokens=1`) stops immediately on the first `'a'` unit after `"ba "` (`<= 6` bytes).
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws(
        [&] { (void)tok->encode("ba " + std::string(10000, 'a'), 3, &processed, &scanned_bytes); },
        "zero-remaining-budget trailing word without punctuation", "exceeds");
    check(processed == 2 && scanned_bytes <= 6,
          "post-budget trailing word stopped within 6 Trie bytes without punctuation");

    processed = 999999;
    scanned_bytes = 999999;
    expect_throws(
        [&] { (void)tok->encode(std::string(10000, ']'), 4, &processed, &scanned_bytes); },
        "repeated ']' budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 4,
          "repeated ']' scan stopped within 4 Trie bytes / 3 piece attempts");

    processed = 999999;
    scanned_bytes = 999999;
    expect_throws(
        [&] { (void)tok->encode(std::string(10000, '['), 4, &processed, &scanned_bytes); },
        "repeated '[' budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 5,
          "repeated '[' scan stopped within 5 Trie bytes / 3 piece attempts");

    // With `strip_accents=false`, three `=\u0338` sequences (and three `=` + 256 U+0315 + U+0338
    // sequences >512 bytes per NFC unit) normalize into a single non-punctuation `[UNK]` token in
    // `max_tokens=3`.
    auto no_strip_json = valid_tokenizer_json();
    no_strip_json["strip_accents"] = false;
    const auto no_strip_tok = load_from_json(no_strip_json);
    const auto neq_res = no_strip_tok->encode("=\xCC\xB8=\xCC\xB8=\xCC\xB8", 3);
    check(neq_res.input_ids == std::vector<std::int32_t>{2, 1, 3},
          "three '=\\u0338' sequences with strip_accents=false compose to '≠≠≠' in max_tokens=3");
    std::string long_nfc_unit = "=";
    for (int i = 0; i < 256; ++i)
        long_nfc_unit += "\xCC\x95"; // U+0315 (cc=232, does not block U+0338 cc=1!)
    long_nfc_unit += "\xCC\xB8";
    const auto neq_long = no_strip_tok->encode(long_nfc_unit + long_nfc_unit + long_nfc_unit, 3);
    check(neq_long.input_ids == std::vector<std::int32_t>{2, 1, 3},
          "three '>512B = + U+0315*256 + U+0338' units compose to one [UNK] in max_tokens=3");
    // Intervening soft hyphens (U+00AD, `Cf`) are stripped by `_clean_text` before NFC, so
    // `"=\u00AD\u0338" * 3` also composes to `"≠≠≠"` and fits in `max_tokens=3`.
    const auto neq_shy =
        no_strip_tok->encode("=\xC2\xAD\xCC\xB8=\xC2\xAD\xCC\xB8=\xC2\xAD\xCC\xB8", 3);
    check(
        neq_shy.input_ids == std::vector<std::int32_t>{2, 1, 3},
        "three '=\\u00AD\\u0338' sequences clean soft hyphens before NFC and fit in max_tokens=3");

    std::string many_ideographic_stops;
    many_ideographic_stops.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_ideographic_stops += "\xE3\x80\x82"; // 。 (U+3002, 3 UTF-8 bytes)
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_ideographic_stops, 4, &processed, &scanned_bytes); },
                  "Unicode punctuation (U+3002) budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 12,
          "U+3002 scan stopped within 12 Trie bytes / 3 piece attempts");

    std::string many_greek_qmarks;
    many_greek_qmarks.reserve(20000);
    for (int i = 0; i < 10000; ++i)
        many_greek_qmarks += "\xCD\xBE"; // U+037E (2 UTF-8 bytes -> ';' under NFC)
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_greek_qmarks, 4, &processed, &scanned_bytes); },
                  "singleton NFC punctuation (U+037E) budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 8,
          "U+037E scan stopped within 8 Trie bytes / 3 piece attempts");

    // Punctuation followed by non-composing combining marks (`.` + U+0301, 3 UTF-8 bytes per unit)
    // still normalizes to `.` + accent and enforces the early token budget after 3 units.
    std::string many_accented_dots;
    many_accented_dots.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_accented_dots += ".\xCC\x81";
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_accented_dots, 4, &processed, &scanned_bytes); },
                  "punctuation + combining mark ('.\\u0301') budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 12,
          "'.\\u0301' scan stopped within 12 Trie bytes / 3 piece attempts");

    // With default `strip_accents=true`, `≠` (U+2260, 3 UTF-8 bytes) decomposes under NFD to
    // `=\u0338` and accent-stripping leaves punctuation `=`, so a run of `≠` also stops at 4 units.
    std::string many_neq;
    many_neq.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_neq += "\xE2\x89\xA0";
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_neq, 4, &processed, &scanned_bytes); },
                  "accent-stripped '≠' -> '=' punctuation budget", "exceeds");
    check(processed == 3 && scanned_bytes <= 12,
          "repeated '≠' scan stopped within 12 Trie bytes / 3 piece attempts");

    // Oversized (>4 KiB) NFC units starting with punctuation (`.` + 2500 * U+0301 = 5001
    // bytes/unit) also stop on the 4th starter without normalizing the remaining units.
    std::string big_punc_unit = ".";
    for (int i = 0; i < 2500; ++i)
        big_punc_unit += "\xCC\x81";
    std::string many_big_units;
    many_big_units.reserve(big_punc_unit.size() * 20);
    for (int i = 0; i < 20; ++i)
        many_big_units += big_punc_unit;
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_big_units, 4, &processed, &scanned_bytes); },
                  ">4 KiB NFC punctuation units budget", "exceeds");
    check(processed == 3 && scanned_bytes <= big_punc_unit.size() * 3 + 2,
          ">4 KiB NFC units stopped at 4th starter without scanning remaining 16 units");

    std::string many_cjk;
    many_cjk.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_cjk += "\xE9\xBB\x8E"; // 黎 (3 UTF-8 bytes)
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_cjk, 4, &processed, &scanned_bytes); },
                  "incremental CJK budget", "exceeds");
    check(processed == 3 && scanned_bytes == 9,
          "CJK scan stopped at 9 Trie bytes (3 CJK chars) / 3 piece attempts");

    std::string many_masks;
    many_masks.reserve(6 * 2000 + 200000);
    for (int i = 0; i < 2000; ++i)
        many_masks += "[MASK]";
    many_masks.append(200000, 'x');
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)tok->encode(many_masks, 8, &processed, &scanned_bytes); },
                  "linear special-token scan budget", "exceeds");
    check(processed == 7 && scanned_bytes <= 43,
          "special-token scan stopped on 7th [MASK] without scanning trailing segment");

    expect_throws([&] { (void)tok->encode(std::string(16 * 1024 * 1024 + 1, 'a'), 32); },
                  "oversized input byte bound", "16 MiB");
    auto non_basic_json = valid_tokenizer_json();
    non_basic_json["do_basic_tokenize"] = false;
    const auto non_basic_tok = load_from_json(non_basic_json);
    // With `do_basic_tokenize=false`, `".."` stays a single unsplit word (`[UNK]`), NOT two `.`s.
    const auto non_basic_dots = non_basic_tok->encode("..", 8);
    check(non_basic_dots.input_ids == std::vector<std::int32_t>{2, 1, 3},
          "do_basic_tokenize=false keeps '..' as one unsplit WordPiece token");
    std::string many_words;
    many_words.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_words += "ba ";
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)non_basic_tok->encode(many_words, 4, &processed, &scanned_bytes); },
                  "incremental non-basic whitespace budget", "exceeds");
    check(processed == 3 && scanned_bytes == 9,
          "non-basic whitespace scan stopped at 9 Trie bytes / 3 piece attempts");

    std::string many_vtabs;
    many_vtabs.reserve(30000);
    for (int i = 0; i < 10000; ++i)
        many_vtabs += "ba\v";
    processed = 999999;
    scanned_bytes = 999999;
    expect_throws([&] { (void)non_basic_tok->encode(many_vtabs, 4, &processed, &scanned_bytes); },
                  "incremental non-basic vertical-tab budget", "exceeds");
    check(processed == 3 && scanned_bytes == 9,
          "non-basic vertical-tab scan stopped at 9 Trie bytes / 3 piece attempts");

    // Two U+037E characters normalize under NFC to `;;` and match protected `never_split` `;;`.
    auto greek_semi_json = valid_tokenizer_json();
    greek_semi_json["vocab"][20] = ";;";
    greek_semi_json["never_split"] = nlohmann::json::array({";;"});
    greek_semi_json["word_shape"].erase("[KEEP]");
    greek_semi_json["word_shape"][";;"] = 9;
    greek_semi_json["word_pronunciation"].erase("[KEEP]");
    greek_semi_json["word_pronunciation"][";;"] = 9;
    const auto greek_semi_tok = load_from_json(greek_semi_json);
    const auto greek_semi_res = greek_semi_tok->encode("\xCD\xBE\xCD\xBE", 8);
    check(greek_semi_res.input_ids == std::vector<std::int32_t>{2, 20, 3},
          "U+037E+U+037E normalizes under NFC to protected never_split ';;'");

    // With `never_split=["BA"]` and `do_lower_case=true`, `"BA."` is checked against `never_split`
    // as the whole word `"BA."` (not `"BA"`), so it lowercases to `"ba."` -> `["ba", "."]`.
    auto prot_ba_json = valid_tokenizer_json();
    prot_ba_json["vocab"][20] = "BA";
    prot_ba_json["never_split"] = nlohmann::json::array({"BA"});
    prot_ba_json["word_shape"].erase("[KEEP]");
    prot_ba_json["word_shape"]["BA"] = 9;
    prot_ba_json["word_pronunciation"].erase("[KEEP]");
    prot_ba_json["word_pronunciation"]["BA"] = 9;
    const auto prot_ba_tok = load_from_json(prot_ba_json);
    const auto prot_ba_dot = prot_ba_tok->encode("BA.", 8);
    check(
        prot_ba_dot.input_ids == std::vector<std::int32_t>{2, 5, 11, 3},
        "BA. with never_split=['BA'] lowercases whole word to ['ba', '.'] instead of ['BA', '.']");
    const auto prot_ba_exact = prot_ba_tok->encode("BA", 8);
    check(prot_ba_exact.input_ids == std::vector<std::int32_t>{2, 20, 3},
          "Exact 'BA' with never_split=['BA'] preserves uppercase 'BA'");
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
