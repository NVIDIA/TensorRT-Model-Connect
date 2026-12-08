/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roformer/runtime/tokenizer.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using trtmc::roformer::RuntimeConfig;
using trtmc::roformer::SmilesSpeTokenizer;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <typename Fn>
void require_throws(Fn&& fn, std::string_view expected_substr, const char* label) {
    try {
        fn();
    } catch (const std::invalid_argument& err) {
        if (std::string_view(err.what()).find(expected_substr) != std::string_view::npos)
            return;
        throw std::runtime_error(std::string(label) + ": wrong message: " + err.what());
    }
    throw std::runtime_error(std::string(label) + ": did not throw invalid_argument");
}

RuntimeConfig make_sample_config(std::int32_t vocab_size = 20) {
    RuntimeConfig cfg;
    cfg.sequence_length = 64;
    cfg.vocab_size = vocab_size;
    cfg.pad_token_id = 0;
    cfg.unk_token_id = 1;
    cfg.cls_token_id = 2;
    cfg.sep_token_id = 3;
    cfg.mask_token_id = 4;
    cfg.vocabulary_id = "roformer";
    return cfg;
}

std::string sample_vocab() {
    // 20 tokens (0..19)
    return "[PAD]\n"
           "[UNK]\n"
           "[CLS]\n"
           "[SEP]\n"
           "[MASK]\n"
           "C\n"      // 5
           "CC\n"     // 6
           "CCC\n"    // 7
           "N\n"      // 8
           "O\n"      // 9
           "(\n"      // 10
           ")\n"      // 11
           "=\n"      // 12
           "(=O)\n"   // 13
           "C(=O)\n"  // 14
           "[C@@H]\n" // 15
           "Br\n"     // 16
           "Cl\n"     // 17
           "%10\n"    // 18
           "X\n";     // 19
}

std::string sample_splits() {
    // Rule 0: (= O -> (=O; Rule 1: (=O ) -> (=O); Rule 2: C (=O) -> C(=O);
    // Rule 3: ( = -> (=; Rule 4: CC C -> CCC; Rule 5: C C -> CC
    return "( =\n"
           "(= O\n"
           "(=O )\n"
           "C (=O)\n"
           "CC C\n"
           "C C\n";
}

void test_smiles_spe_semantics_and_batch_rank() {
    const auto cfg = make_sample_config(20);
    auto tok = SmilesSpeTokenizer::create(sample_vocab(), sample_splits(), cfg);
    require(tok->vocab_size() == 20, "vocab size mismatch");

    // 1. Standard masked peptide motif: CC(=O)[MASK][C@@H](C)C(=O)O
    // Before [MASK]: C + C(=O) -> [5, 14]; [MASK] -> [4];
    // After [MASK]: [C@@H] ( C ) C(=O) O -> [15, 10, 5, 11, 14, 9]
    const auto masked = tok->encode_framed("CC(=O)[MASK][C@@H](C)C(=O)O", 64);
    const std::vector<std::int32_t> expected_masked = {2, 5, 14, 4, 15, 10, 5, 11, 14, 9, 3};
    require(masked == expected_masked, "masked peptide tokenization mismatch");

    // 2. Adversarial overlapping rule order: rule 4 is (CC, C) -> CCC, rule 5 is (C, C) -> CC.
    // On "CCCCC": batch rank 5 merges (0,1) and (2,3) -> ["CC", "CC", "C"];
    // then neither ("CC", "CC") nor ("CC", "C")? Wait: ("CC", "C") IS at (1, 2)!
    // Let's check exact SPE_Tokenizer behavior on "CCCCC" with "CC C\nC C\n":
    // Step 1: only rank 5 (C, C) exists at 0,1,2,3 -> non-overlapping merges at 0 and 2 -> ["CC",
    // "CC", "C"]. Step 2: ("CC", "C") at index 1 has rank 4 -> merges to ["CC", "CCC"] -> [6, 7]!
    // Whereas naive single-pop PQ would merge (0,1)->"CC", immediately fire rank 4
    // ("CC","C")->"CCC" at 0, then merge (3,4)->"CC", yielding ["CCC", "CC"] ([7, 6] — WRONG
    // ORDER!).
    const auto overlap = tok->encode_framed("CCCCC", 64);
    const std::vector<std::int32_t> expected_overlap = {2, 6, 7, 3};
    require(overlap == expected_overlap, "batch-rank SPE merge order disagreed with SPE_Tokenizer");

    // 3. Single-codepoint fast path vs multi-codepoint atomwise filter:
    // "X" (1 codepoint, not in SMILES atomwise regex, in vocab at 19) -> [2, 19, 3]
    // "XX" (2 codepoints, atomwise=[] -> "".split(" ") = [""] -> UNK=1) -> [2, 1, 3]
    require(tok->encode_framed("X", 64) == std::vector<std::int32_t>{2, 19, 3},
            "1-codepoint fast path failed on 'X'");
    require(tok->encode_framed("XX", 64) == std::vector<std::int32_t>{2, 1, 3},
            "2-codepoint non-atom string failed on 'XX'");

    // 4. Empty string & whitespace edge cases matching SMILES_SPE_Tokenizer:
    // "" -> [CLS, SEP]
    // " " -> 1 codepoint " " -> split(' ') -> ["", ""] -> [CLS, UNK, UNK, SEP]
    // "  " -> 2 codepoints -> atomwise=[] -> [""] -> [CLS, UNK, SEP]
    require(tok->encode_framed("", 64) == std::vector<std::int32_t>{2, 3}, "empty string mismatch");
    require(tok->encode_framed(" ", 64) == std::vector<std::int32_t>{2, 1, 1, 3},
            "single space mismatch");
    require(tok->encode_framed("  ", 64) == std::vector<std::int32_t>{2, 1, 3},
            "double space mismatch");

    // 5. Halogens, two-digit rings, bracketed atoms with spaces, unmatched brackets:
    // "BrCl%10" -> [CLS, 16, 17, 18, SEP]
    require(tok->encode_framed("BrCl%10", 64) == std::vector<std::int32_t>{2, 16, 17, 18, 3},
            "halogen / %10 tokenization mismatch");
    // "[C H]C" -> atomwise ["[C H]", "C"] -> joined "[C H] C" -> split(' ') ["[C", "H]", "C"] ->
    // [2, 1, 1, 5, 3]
    require(tok->encode_framed("[C H]C", 64) == std::vector<std::int32_t>{2, 1, 1, 5, 3},
            "bracket-with-space split mismatch");
    // "[]C" -> empty [] skipped, C matched -> [2, 5, 3]
    require(tok->encode_framed("[]C", 64) == std::vector<std::int32_t>{2, 5, 3},
            "empty bracket handling mismatch");
}

void test_bounds_and_invalid_inputs() {
    const auto cfg = make_sample_config(20);
    auto tok = SmilesSpeTokenizer::create(sample_vocab(), sample_splits(), cfg);

    // Exact budget boundary: "[MASK]" -> [CLS, MASK, SEP] (length 3)
    require(tok->encode_framed("[MASK]", 3) == std::vector<std::int32_t>{2, 4, 3},
            "exact sequence_length=3 should succeed");
    require_throws([&] { (void)tok->encode_framed("[MASK]", 2); }, "exceeds sequence_length",
                   "sequence_length=2 overflow");
    require_throws([&] { (void)tok->encode_framed("CN", 3); }, "exceeds sequence_length",
                   "2 body tokens at max_len=3");

    // Raw NUL and malformed UTF-8 rejected
    require_throws([&] { (void)tok->encode_framed(std::string_view("C\0N", 3), 64); }, "NUL",
                   "raw NUL in input");
    require_throws([&] { (void)tok->encode_framed("\xC3", 64); }, "UTF-8",
                   "truncated 2-byte UTF-8");
    require_throws([&] { (void)tok->encode_framed("\xC0\xAF", 64); }, "scalar",
                   "overlong 2-byte UTF-8");
    require_throws([&] { (void)tok->encode_framed("\xED\xA0\x80", 64); }, "scalar",
                   "UTF-16 surrogate in UTF-8");

    // Oversized byte input rejected BEFORE UTF-8 validation (even if suffix has invalid UTF-8)
    std::string huge(5000, 'C');
    huge[4999] = '\xC3';
    require_throws([&] { (void)tok->encode_framed(huge, 8); }, "byte budget",
                   "byte budget checked before UTF-8 scan");

    // Long unmatched '[' run completes in linear time and frames cleanly as [CLS, UNK, SEP]
    const std::string unmatched_brackets(3000, '[');
    require(tok->encode_framed(unmatched_brackets, 64) == std::vector<std::int32_t>{2, 1, 3},
            "linear-time unmatched bracket run mismatch");
    require(tok->encode_framed("[[[C@@H]C", 64) == std::vector<std::int32_t>{2, 1, 5, 3},
            "nested opening brackets before closing bracket mismatch");

    // Long unmergeable segment stops atomization once max_atoms is exceeded
    const std::string unmergeable_n(200, 'N');
    require_throws([&] { (void)tok->encode_framed(unmergeable_n, 8); }, "exceeds sequence_length",
                   "bounded atomization on unmergeable run");

    // Order-independent merge span: CCCC C (rule 0), CC CC (rule 1), C C (rule 2) merges "CCCCC"
    // into 1 body token ([CLS, UNK, SEP], length 3) even when max_sequence_length == 3.
    auto rev_tok = SmilesSpeTokenizer::create(sample_vocab(), "CCCC C\nCC CC\nC C\n", cfg);
    require(rev_tok->encode_framed("CCCCC", 3) == std::vector<std::int32_t>{2, 1, 3},
            "order-independent merge span rejected valid 1-token merge");

    // Merge span > 65,536 atoms (16 doubling steps + 1 extra 'C' = 65,537 'C's -> 1 body token
    // alongside 2,045 [MASK] tokens under sequence_length=2048)
    std::string deep_splits;
    std::string cur = "C";
    for (int p = 0; p < 16; ++p) {
        deep_splits += cur + " " + cur + "\n";
        cur += cur;
    }
    deep_splits += cur + " C\n";
    auto deep_tok = SmilesSpeTokenizer::create(sample_vocab(), deep_splits, cfg);
    std::string masks_plus_run;
    masks_plus_run.reserve(2045U * 6U + 65537U);
    for (int m = 0; m < 2045; ++m)
        masks_plus_run += "[MASK]";
    masks_plus_run.append(65537U, 'C');
    const auto deep_ids = deep_tok->encode_framed(masks_plus_run, 2048);
    require(deep_ids.size() == 2048U && deep_ids.front() == 2 && deep_ids[2046] == 1 &&
                deep_ids.back() == 3,
            "merge span above 65,536 atoms must merge into 1 body token");

    // Unicode whitespace and control bytes rejected in vocab.txt / splits.txt
    std::string bad_vocab = sample_vocab();
    bad_vocab.replace(bad_vocab.find("X\n"), 2, "C\xC2\xA0N\n");
    require_throws([&] { (void)SmilesSpeTokenizer::create(bad_vocab, sample_splits(), cfg); },
                   "whitespace or control", "NBSP in vocab.txt");
    require_throws([&] { (void)SmilesSpeTokenizer::create(sample_vocab(), "C\x01 N\n", cfg); },
                   "Invalid character", "control byte in splits.txt");

    // Malformed vocab.txt / splits.txt rejected at construction
    require_throws(
        [&] { (void)SmilesSpeTokenizer::create(sample_vocab() + "extra\n", sample_splits(), cfg); },
        "vocab.txt size", "vocab size mismatch");
    const std::string oversized_vocab(17U * 1024U * 1024U, 'A');
    require_throws([&] { (void)SmilesSpeTokenizer::create(oversized_vocab, sample_splits(), cfg); },
                   "exceeds byte bounds", "oversized vocab section");
    require_throws([&] { (void)SmilesSpeTokenizer::create(sample_vocab(), "C C C\n", cfg); },
                   "merge rule", "3-token merge rule");
    require_throws([&] { (void)SmilesSpeTokenizer::create(sample_vocab(), "", cfg); },
                   "no merge rules", "empty splits");
}

} // namespace

int main() {
    try {
        test_smiles_spe_semantics_and_batch_rank();
        test_bounds_and_invalid_inputs();
    } catch (const std::exception& err) {
        std::cerr << "test_roformer_tokenizer FAILED: " << err.what() << '\n';
        return 1;
    }
    return 0;
}
