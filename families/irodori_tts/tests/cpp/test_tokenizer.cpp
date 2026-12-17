/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace trtmc::irodori_tts;

    if (argc == 4 && std::string_view(argv[1]) == "--encode") {
        try {
            std::ifstream in(argv[2], std::ios::binary);
            std::ostringstream buf;
            buf << in.rdbuf();
            UnigramTokenizer tok(buf.str());
            const auto ids = tok.encode(argv[3], false, 1);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (i > 0)
                    std::cout << ' ';
                std::cout << ids[i];
            }
            std::cout << '\n';
            return 0;
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 2;
        }
    }

    nlohmann::json vocab = nlohmann::json::array();
    vocab.push_back({"<unk>", 0.0});
    vocab.push_back({"<s>", 0.0});
    vocab.push_back({"</s>", 0.0});
    vocab.push_back({"<pad>", 0.0});
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab.push_back({std::string(buf), 0.0});
    }
    // Base pieces starting at ID 260.
    vocab.push_back({"こん", -1.0});            // 260
    vocab.push_back({"にちは", -1.0});          // 261
    vocab.push_back({"こんにちは", -0.5});      // 262
    vocab.push_back({"▁", -1.5});               // 263
    vocab.push_back({"世界", -1.0});            // 264
    vocab.push_back({"こんにちは▁世界", -0.1}); // 265: crosses space boundary

    nlohmann::json tok = {
        {"added_tokens",
         {
             {{"id", 0}, {"content", "<unk>"}},
             {{"id", 1}, {"content", "<s>"}},
             {{"id", 266}, {"content", "<whisper>"}},
             {{"id", 267}, {"content", "</whisper>"}},
         }},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Metaspace"},
          {"replacement", "\xE2\x96\x81"},
          {"prepend_scheme", "never"},
          {"split", true}}},
        {"model", {{"type", "Unigram"}, {"unk_id", 0}, {"byte_fallback", true}, {"vocab", vocab}}},
    };

    UnigramTokenizer tokenizer(tok.dump());
    if (tokenizer.base_vocab_size() != 266 || tokenizer.vocab_size() != 268 ||
        !tokenizer.has_byte_fallback() || !tokenizer.has_added_token(266)) {
        std::cerr << "Unexpected tokenizer metadata\n";
        return 1;
    }

    // With Metaspace split=true, Viterbi must NOT merge across the replacement split boundary.
    const auto ids = tokenizer.encode("<whisper>こんにちは 世界</whisper>!", true, 1);
    const std::vector<std::int32_t> expected{1, 266, 262, 263, 264, 267, 4 + static_cast<int>('!')};
    if (ids != expected) {
        std::cerr << "Token ID mismatch (split=true): got";
        for (auto id : ids)
            std::cerr << ' ' << id;
        std::cerr << '\n';
        return 1;
    }

    // With Metaspace split=false (Irodori-TTS checkpoint setting), pieces may span '▁'.
    auto tok_nosplit = tok;
    tok_nosplit["pre_tokenizer"]["split"] = false;
    UnigramTokenizer nosplit(tok_nosplit.dump());
    const auto nosplit_ids = nosplit.encode("こんにちは 世界", false, 1);
    if (nosplit_ids != std::vector<std::int32_t>{265}) {
        std::cerr << "Expected merged piece 265 for split=false\n";
        return 1;
    }

    // Unsupported normalizer, pre_tokenizer, and added_tokens flags must be rejected.
    auto expect_bad_schema = [](const nlohmann::json& bad_json, const char* label) -> bool {
        try {
            UnigramTokenizer bad(bad_json.dump());
            std::cerr << "Expected schema rejection for " << label << '\n';
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    auto bad_norm = tok;
    bad_norm["normalizer"] = {{"type", "NFC"}};
    if (!expect_bad_schema(bad_norm, "non-null normalizer"))
        return 1;
    auto ok_ver = tok;
    ok_ver["version"] = "1.0";
    (void)UnigramTokenizer(ok_ver.dump());
    auto bad_ver_str = tok;
    bad_ver_str["version"] = "2.0";
    if (!expect_bad_schema(bad_ver_str, "version==2.0"))
        return 1;
    auto bad_ver_null = tok;
    bad_ver_null["version"] = nullptr;
    if (!expect_bad_schema(bad_ver_null, "version==null"))
        return 1;
    auto bad_ver_int = tok;
    bad_ver_int["version"] = 1;
    if (!expect_bad_schema(bad_ver_int, "version==1"))
        return 1;
    auto bad_pre = tok;
    bad_pre["pre_tokenizer"] = {{"type", "Whitespace"}};
    if (!expect_bad_schema(bad_pre, "Whitespace pre_tokenizer"))
        return 1;
    auto bad_scheme = tok;
    bad_scheme["pre_tokenizer"]["prepend_scheme"] = "sometimes";
    if (!expect_bad_schema(bad_scheme, "invalid prepend_scheme"))
        return 1;
    auto bad_added = tok;
    bad_added["added_tokens"][2]["lstrip"] = true;
    if (!expect_bad_schema(bad_added, "added_tokens lstrip=true"))
        return 1;
    auto bad_unk = tok;
    bad_unk["model"]["unk_id"] = 266;
    if (!expect_bad_schema(bad_unk, "unk_id pointing to added scope token"))
        return 1;
    // Non-contiguous added token IDs above base vocab (gap at 267) must be rejected.
    auto gap_added = tok;
    gap_added["added_tokens"][3]["id"] = 268;
    if (!expect_bad_schema(gap_added, "non-contiguous added_tokens above base vocab"))
        return 1;
    // Added token reusing a base vocabulary ID with a different spelling must be rejected.
    auto conflicting_base_added = tok;
    conflicting_base_added["added_tokens"][1]["content"] = "<wrong_bos>";
    if (!expect_bad_schema(conflicting_base_added, "added_tokens conflicts with base vocab piece"))
        return 1;
    // Conflicting duplicate JSON keys in tokenizer.json must be rejected.
    {
        std::string raw = tok.dump();
        const std::size_t pos = raw.find("\"unk_id\":0");
        if (pos == std::string::npos) {
            std::cerr << "Could not locate unk_id in serialized tokenizer fixture\n";
            return 1;
        }
        raw.insert(pos, "\"unk_id\":1,");
        bool dup_rejected = false;
        try {
            UnigramTokenizer bad(raw);
            (void)bad;
        } catch (const std::runtime_error&) {
            dup_rejected = true;
        }
        if (!dup_rejected) {
            std::cerr << "Expected rejection for duplicate JSON key in tokenizer.json\n";
            return 1;
        }
    }

    // Token budget must reject over-limit inputs.
    bool budget_rejected = false;
    try {
        (void)tokenizer.encode("<whisper>こんにちは 世界</whisper>!", true, 1, 3);
    } catch (const std::invalid_argument&) {
        budget_rejected = true;
    }
    if (!budget_rejected) {
        std::cerr << "Expected token budget rejection\n";
        return 1;
    }

    // byte_fallback=false must emit <unk> (0) instead of byte tokens even when <0xXX> exist.
    auto tok_no_bf = tok;
    tok_no_bf["model"]["byte_fallback"] = false;
    UnigramTokenizer no_bf(tok_no_bf.dump());
    if (no_bf.has_byte_fallback()) {
        std::cerr << "Expected byte_fallback=false\n";
        return 1;
    }
    const auto unk_ids = no_bf.encode("!!", false, 1);
    if (unk_ids != std::vector<std::int32_t>{0}) {
        std::cerr << "Expected single <unk> for consecutive unknown chars without byte_fallback\n";
        return 1;
    }

    // Duplicate byte token when byte_fallback=true must be rejected.
    auto tok_dup_byte = tok;
    tok_dup_byte["model"]["vocab"].push_back({"<0x00>", 0.0});
    bool dup_rejected = false;
    try {
        UnigramTokenizer bad(tok_dup_byte.dump());
    } catch (const std::runtime_error&) {
        dup_rejected = true;
    }
    if (!dup_rejected) {
        std::cerr << "Expected duplicate byte fallback rejection\n";
        return 1;
    }

    // Embedded NUL must be rejected.
    std::string nul_tok = tok.dump();
    nul_tok.push_back('\0');
    bool nul_rejected = false;
    try {
        UnigramTokenizer bad(nul_tok);
    } catch (const std::runtime_error&) {
        nul_rejected = true;
    }
    if (!nul_rejected) {
        std::cerr << "Expected embedded NUL rejection\n";
        return 1;
    }

    // Non-null padding, truncation, and lowercase hex byte fallback tokens must be rejected.
    for (const char* key : {"padding", "truncation"}) {
        auto bad_cfg = tok;
        bad_cfg[key] = nlohmann::json{{"max_length", 16}};
        bool rejected = false;
        try {
            UnigramTokenizer bad(bad_cfg.dump());
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected) {
            std::cerr << "Expected rejection of non-null " << key << "\n";
            return 1;
        }
    }
    {
        auto lower_byte_vocab = nlohmann::json::array();
        lower_byte_vocab.push_back({"<unk>", 0.0});
        for (int b = 0; b < 256; ++b) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), b == 0xC3 ? "<0xc3>" : "<0x%02X>", b);
            lower_byte_vocab.push_back({std::string(buf), 0.0});
        }
        nlohmann::json lower_tok = {{"model",
                                     {{"type", "Unigram"},
                                      {"unk_id", 0},
                                      {"byte_fallback", true},
                                      {"vocab", lower_byte_vocab}}}};
        bool lower_rejected = false;
        try {
            UnigramTokenizer bad(lower_tok.dump());
        } catch (const std::runtime_error&) {
            lower_rejected = true;
        }
        if (!lower_rejected) {
            std::cerr << "Expected rejection of lowercase byte fallback token <0xc3>\n";
            return 1;
        }
    }
    return 0;
}
