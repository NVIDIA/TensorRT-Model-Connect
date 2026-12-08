/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zaya/runtime/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::string build_sample_tables() {
    nlohmann::json tokens = nlohmann::json::array();
    tokens.push_back("<pad>");      // 0
    tokens.push_back("<eos>");      // 1
    tokens.push_back("<bos>");      // 2
    tokens.push_back("<unk>");      // 3
    tokens.push_back("<|im_end|>"); // 4
    nlohmann::json bytes = nlohmann::json::array();
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        bytes.push_back(static_cast<int>(tokens.size()));
        tokens.push_back(std::string(buf));
    }
    const int id_sp = static_cast<int>(tokens.size());
    tokens.push_back("\xE2\x96\x81");
    const int id_a = static_cast<int>(tokens.size());
    tokens.push_back("a");
    const int id_b = static_cast<int>(tokens.size());
    tokens.push_back("b");
    const int id_ab = static_cast<int>(tokens.size());
    tokens.push_back("ab");
    const int id_sp_a = static_cast<int>(tokens.size());
    tokens.push_back("\xE2\x96\x81"
                     "a");
    const int id_think = static_cast<int>(tokens.size());
    tokens.push_back("<think>");
    const int id_t1 = static_cast<int>(tokens.size());
    tokens.push_back("\t");
    const int id_t2 = static_cast<int>(tokens.size());
    tokens.push_back("\t\t");
    const int base_vocab_size = static_cast<int>(tokens.size());
    const int id_spaces4 = static_cast<int>(tokens.size());
    tokens.push_back("    ");

    nlohmann::json merges = nlohmann::json::array({
        {id_a, id_b, id_ab},
        {id_sp, id_a, id_sp_a},
    });
    nlohmann::json added = nlohmann::json::array({
        {"<pad>", 0, true, false},
        {"<bos>", 2, true, false},
        {"<|im_end|>", 4, true, false},
        {"<think>", id_think, false, true},
        {"\t", id_t1, false, false},
        {"\t\t", id_t2, false, false},
        {"\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81", id_spaces4, false, true},
    });
    return nlohmann::json{
        {"base_vocab_size", base_vocab_size},
        {"tokens", tokens},
        {"bytes", bytes},
        {"merges", merges},
        {"added", added},
    }
        .dump();
}

std::string build_extra_spacemark_tables() {
    nlohmann::json tokens = nlohmann::json::array();
    tokens.push_back("<pad>");
    tokens.push_back("<eos>");
    tokens.push_back("<bos>");
    tokens.push_back("<unk>");
    nlohmann::json bytes = nlohmann::json::array();
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        bytes.push_back(static_cast<int>(tokens.size()));
        tokens.push_back(std::string(buf));
    }
    const int base_vocab_size = static_cast<int>(tokens.size());
    const int id_extra_sp = static_cast<int>(tokens.size());
    tokens.push_back("\xE2\x96\x81");
    nlohmann::json added = nlohmann::json::array({
        {"<bos>", 2, true, false},
        {"\xE2\x96\x81", id_extra_sp, false, false},
    });
    return nlohmann::json{
        {"base_vocab_size", base_vocab_size}, {"tokens", tokens}, {"bytes", bytes},
        {"merges", nlohmann::json::array()},  {"added", added},
    }
        .dump();
}

} // namespace

int main() {
    using namespace trtmc::zaya;

    const auto tables = build_sample_tables();
    Tokenizer tok(tables, 300, 2);
    require(tok.vocabulary_size() == 270, "vocabulary_size mismatch");

    // Normalized trie key longer than canonical spelling fits within 1-token budget after BOS.
    const auto enc_norm_key = tok.encode("\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81\xE2\x96\x81", 2);
    require(enc_norm_key == (std::vector<std::int32_t>{2, 269}),
            "normalized added key length must be counted in byte budget");

    // Non-normalized extra added token U+2581 matches raw U+2581, not normalized ASCII space.
    Tokenizer extra_sp_tok(build_extra_spacemark_tables(), 300, 2);
    require(extra_sp_tok.encode_raw("\xE2\x96\x81", 8) == (std::vector<std::int32_t>{260}),
            "raw U+2581 should hit raw added trie");
    require(extra_sp_tok.encode_raw(" ", 8) ==
                (std::vector<std::int32_t>{4 + 0xE2, 4 + 0x96, 4 + 0x81}),
            "normalized space must not hit extra non-normalized added token in BPE vocab");

    // Plain prompt and explicit <bos> both prepend BOS unconditionally (matching
    // TemplateProcessing).
    const auto enc1 = tok.encode("ab a", 16);
    require(enc1 == (std::vector<std::int32_t>{2, 264, 265}), "encode plain prompt");
    require(tok.decode(enc1) == "ab a", "decode plain prompt");

    const auto enc2 = tok.encode("<bos>ab", 16);
    require(enc2 == (std::vector<std::int32_t>{2, 2, 264}), "encode explicit bos");

    // Longest-match raw added token (\t\t beats \t) and normalized added token (<think>).
    const auto enc3 = tok.encode_raw("\t\t<think>ab", 16);
    require(enc3 == (std::vector<std::int32_t>{268, 266, 264}), "added token matching");
    require(tok.decode(enc3) == "\t\t<think>ab", "decode added tokens");

    // Byte fallback encodes UTF-8 bytes and decodes valid and invalid sequences identically to HF.
    const auto enc_utf8 = tok.encode_raw("\xF0\x9F\x99\x82", 16);
    require(enc_utf8 == (std::vector<std::int32_t>{5 + 0xF0, 5 + 0x9F, 5 + 0x99, 5 + 0x82}),
            "byte fallback encode");
    require(tok.decode(enc_utf8) == "\xF0\x9F\x99\x82", "byte fallback decode");

    // Mixed valid + invalid byte-fallback run emits one U+FFFD per byte.
    require(tok.decode({5 + 0x41, 5 + 0xFF, 5 + 0x42}) == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD",
            "invalid byte-fallback run decode");

    // Invalid UTF-8 input is rejected.
    bool threw = false;
    try {
        (void)tok.encode_raw("\xF0\x9F", 16);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "invalid UTF-8 must throw");

    // Budget enforcement rejects oversized input before scanning UTF-8.
    threw = false;
    try {
        (void)tok.encode("ab a ab a", 2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "oversized encode must throw");

    std::string oversized_invalid(100, '\xFF');
    threw = false;
    try {
        (void)tok.encode_raw(oversized_invalid, 2);
    } catch (const std::invalid_argument& ex) {
        threw = std::string(ex.what()).find("budget") != std::string::npos;
    }
    require(threw, "oversized invalid UTF-8 must fail on budget before UTF-8 scan");

    // Malformed merge result spelling is rejected at load.
    auto bad_merge = nlohmann::json::parse(tables);
    bad_merge["merges"][0][2] = 262; // 'a' + 'b' claimed to produce 'a'
    threw = false;
    try {
        Tokenizer bad(bad_merge.dump(), 300, 2);
    } catch (const std::invalid_argument& ex) {
        threw = std::string(ex.what()).find("disagrees with operands") != std::string::npos;
    }
    require(threw, "mismatched merge spelling must throw");

    // Duplicate added ID across raw and normalized tries is rejected at load.
    auto dup_id = nlohmann::json::parse(tables);
    dup_id["added"].push_back({"<think>", 266, true, false});
    threw = false;
    try {
        Tokenizer bad(dup_id.dump(), 300, 2);
    } catch (const std::invalid_argument& ex) {
        threw = std::string(ex.what()).find("duplicate Zaya added token ID") != std::string::npos;
    }
    require(threw, "duplicate added token ID must throw");

    // Unreferenced extra token ID beyond base_vocab_size is rejected at load.
    auto orphan_extra = nlohmann::json::parse(tables);
    orphan_extra["tokens"].push_back("<orphan>");
    threw = false;
    try {
        Tokenizer bad(orphan_extra.dump(), 300, 2);
    } catch (const std::invalid_argument& ex) {
        threw = std::string(ex.what()).find("extra Zaya token ID") != std::string::npos;
    }
    require(threw, "unreferenced extra token ID must throw");

    // Added token claiming a byte-fallback ID is rejected at load.
    auto byte_claim = nlohmann::json::parse(tables);
    byte_claim["added"].push_back({"<0x00>", 5, false, false});
    threw = false;
    try {
        Tokenizer bad(byte_claim.dump(), 300, 2);
    } catch (const std::invalid_argument& ex) {
        threw = std::string(ex.what()).find("byte-fallback ID") != std::string::npos;
    }
    require(threw, "added token claiming byte-fallback ID must throw");

    // Merge touching a special token is rejected at load.
    auto special_merge = nlohmann::json::parse(tables);
    special_merge["added"].push_back({"a", 262, true, false});
    threw = false;
    try {
        Tokenizer bad(special_merge.dump(), 300, 2);
    } catch (const std::invalid_argument& ex) {
        threw = std::string(ex.what()).find("special token") != std::string::npos;
    }
    require(threw, "merge referencing special token must throw");

    return 0;
}
