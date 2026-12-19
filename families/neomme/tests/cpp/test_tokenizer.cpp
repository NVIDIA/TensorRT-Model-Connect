/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/digits_table.h"
#include "families/neomme/runtime/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using nlohmann::json;
using trtmc::neomme::NeoMMETokenizer;

void require_true(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template <class Fn>
void require_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(msg);
}

void encode_utf8(char32_t cp, std::string& out) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

json make_minimal_tokenizer_json() {
    json vocab = json::object();
    vocab["<pad>"] = 0;
    vocab["<mask>"] = 1;
    vocab["<doc>"] = 2;
    vocab["<img>"] = 3;
    vocab["<row>"] = 4;

    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b)
        direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b)
        direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b)
        direct[static_cast<std::size_t>(b)] = true;
    char32_t extra = 0;
    int next_id = 5;
    for (int b = 0; b < 256; ++b) {
        const char32_t cp =
            direct[static_cast<std::size_t>(b)] ? static_cast<char32_t>(b) : (256U + extra++);
        std::string sym;
        encode_utf8(cp, sym);
        vocab[sym] = next_id++;
    }
    // Add merged pieces "ab", "abc", "12" (to verify Digits prevents "1" + "2" -> "12"!).
    vocab["ab"] = next_id++;
    vocab["abc"] = next_id++;
    vocab["12"] = next_id++;

    auto added = json::array();
    const std::vector<std::pair<std::string, int>> specials{
        {"<pad>", 0}, {"<mask>", 1}, {"<doc>", 2}, {"<img>", 3}, {"<row>", 4}};
    for (const auto& [s, id] : specials) {
        added.push_back({{"id", id},
                         {"content", s},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
    }

    return {{"version", "1.0"},
            {"normalizer", nullptr},
            {"added_tokens", added},
            {"pre_tokenizer",
             {{"type", "Sequence"},
              {"pretokenizers", json::array({{{"type", "Digits"}, {"individual_digits", true}},
                                             {{"type", "ByteLevel"},
                                              {"add_prefix_space", false},
                                              {"trim_offsets", true},
                                              {"use_regex", false}}})}}},
            {"post_processor",
             {{"type", "TemplateProcessing"},
              {"single", json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})},
              {"pair", json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
                                    {{"Sequence", {{"id", "B"}, {"type_id", 1}}}}})},
              {"special_tokens", json::object()}}},
            {"decoder",
             {{"type", "ByteLevel"},
              {"add_prefix_space", true},
              {"trim_offsets", true},
              {"use_regex", true}}},
            {"model",
             {{"type", "BPE"},
              {"vocab", vocab},
              {"merges", json::array({json::array({"a", "b"}), json::array({"ab", "c"}),
                                      json::array({"1", "2"})})}}}};
}

std::string slurp_file(const std::string& path, std::size_t max_bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open file: " + path);
    std::string buf(max_bytes + 1U, '\0');
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto got = static_cast<std::size_t>(in.gcount());
    if (got > max_bytes)
        throw std::invalid_argument("probe input file exceeds size limit: " + path);
    buf.resize(got);
    return buf;
}

int run_probe(int argc, char** argv) {
    if (argc < 2 || argv[1] == nullptr)
        throw std::invalid_argument("missing probe mode");
    const std::string mode = argv[1];
    if (mode == "--probe-encode") {
        if (argc != 4 || argv[2] == nullptr || argv[3] == nullptr)
            throw std::invalid_argument("Usage: --probe-encode TOKENIZER_JSON SAMPLES_JSON");
    } else if (mode == "--probe-decode-vocab") {
        if (argc != 3 || argv[2] == nullptr)
            throw std::invalid_argument("Usage: --probe-decode-vocab TOKENIZER_JSON");
    } else if (mode == "--probe-invalid") {
        if (argc != 4 || argv[2] == nullptr || argv[3] == nullptr)
            throw std::invalid_argument("Usage: --probe-invalid TOKENIZER_JSON INPUT_FILE");
    } else {
        throw std::invalid_argument("unknown probe invocation");
    }

    const std::string tok_bytes = slurp_file(argv[2], 64ULL * 1024ULL * 1024ULL);
    const auto tok = NeoMMETokenizer::from_json_bytes(tok_bytes.data(), tok_bytes.size());

    if (mode == "--probe-encode") {
        const auto texts = json::parse(slurp_file(argv[3], 4ULL * 1024ULL * 1024ULL));
        json out = json::array();
        for (const auto& item : texts) {
            const std::string s = item.get<std::string>();
            const auto encoded = tok.encode(s, 4096U);
            std::vector<std::int32_t> ids;
            json offsets = json::array();
            for (const auto& e : encoded) {
                ids.push_back(e.id);
                offsets.push_back({e.byte_begin, e.byte_end});
            }
            const trtmc::Span<const std::int32_t> span{ids.data(), ids.size()};
            out.push_back({{"ids", ids},
                           {"offsets", offsets},
                           {"decoded_skip", tok.decode(span, true)},
                           {"decoded_all", tok.decode(span, false)}});
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    if (mode == "--probe-decode-vocab") {
        const int n = tok.vocab_entries();
        json out = json::array();
        for (int id = 0; id < n; ++id) {
            const std::int32_t v = id;
            out.push_back(tok.decode({&v, 1U}, false));
        }
        std::cout << out.dump() << '\n';
        return 0;
    }
    const std::string bad = slurp_file(argv[3], 8ULL * 1024ULL * 1024ULL);
    (void)tok.encode(bad, 256U);
    return 0;
}

void run_unit_tests() {
    const json base = make_minimal_tokenizer_json();
    const std::string dumped = base.dump();
    const auto tok = NeoMMETokenizer::from_json_bytes(dumped.data(), dumped.size());

    // 1. Special tokens, BPE merge priority ("abc"), and Digits individual split ("1", "2" not
    // merged to "12").
    const std::string sample = "<doc>abc12\xEF\xBC\x92\xE2\x85\xA3"; // "<doc>abc12２Ⅳ"
    const auto enc = tok.encode(sample, 64U);
    require_true(enc.size() >= 6U,
                 "expected separate tokens for <doc>, abc, 1, 2, fullwidth 2, IV");
    require_true(enc[0].id == 2 && enc[0].byte_begin == 0 && enc[0].byte_end == 5,
                 "<doc> special token mismatch");
    require_true(enc[1].id == tok.token_id("abc") && enc[1].byte_begin == 5 && enc[1].byte_end == 8,
                 "BPE priority merge abc failed");
    require_true(enc[2].id != tok.token_id("12") && enc[2].byte_begin == 8 &&
                     enc[2].byte_end == 9 && enc[3].byte_begin == 9 && enc[3].byte_end == 10,
                 "Digits pre-tokenizer failed to isolate ASCII digits");

    std::vector<std::int32_t> ids;
    for (const auto& t : enc)
        ids.push_back(t.id);
    require_true(tok.decode({ids.data(), ids.size()}, false) == sample,
                 "roundtrip decode(skip=false) mismatch");
    require_true(tok.decode({ids.data(), ids.size()}, true) == sample.substr(5),
                 "roundtrip decode(skip=true) mismatch");

    // 2. Unicode numeric boundary checks.
    require_true(
        trtmc::neomme::is_unicode_numeric(U'0') && trtmc::neomme::is_unicode_numeric(U'9') &&
            !trtmc::neomme::is_unicode_numeric(U'/') && !trtmc::neomme::is_unicode_numeric(U':') &&
            trtmc::neomme::is_unicode_numeric(0xFF12U) &&
            trtmc::neomme::is_unicode_numeric(0x2163U) &&
            trtmc::neomme::is_unicode_numeric(0x10107U) &&
            !trtmc::neomme::is_unicode_numeric(0x1F642U),
        "Unicode numeric table boundary check failed");

    // 3. Reject malformed UTF-8, overlong sequences, UTF-16 surrogates, empty input, budget
    // overflow.
    require_throws([&] { (void)tok.encode("", 16U); }, "empty text must fail");
    require_throws([&] { (void)tok.encode(std::string("\xFF", 1), 16U); },
                   "invalid lead byte must fail");
    require_throws([&] { (void)tok.encode(std::string("\xC0\xAF", 2), 16U); },
                   "overlong 2-byte UTF-8 must fail");
    require_throws([&] { (void)tok.encode(std::string("\xED\xA0\x80", 3), 16U); },
                   "UTF-16 surrogate must fail");
    require_throws([&] { (void)tok.encode(std::string("\xF0\x9F\x99", 3), 16U); },
                   "truncated 4-byte UTF-8 must fail");
    require_throws([&] { (void)tok.encode("12345", 4U); }, "token budget overflow must fail");

    // 4. Reject raw NULs, duplicate JSON keys, wrong version, regex=true, duplicate vocab IDs,
    // added-token merges.
    std::string with_nul = dumped;
    with_nul.push_back('\0');
    require_throws(
        [&] { (void)NeoMMETokenizer::from_json_bytes(with_nul.data(), with_nul.size()); },
        "raw NUL in tokenizer.json must fail");

    const std::string dup_key = std::string("{\"version\":\"1.0\",") + dumped.substr(1);
    bool caught_dup = false;
    try {
        (void)NeoMMETokenizer::from_json_bytes(dup_key.data(), dup_key.size());
    } catch (const std::exception& e) {
        caught_dup = std::string(e.what()).find("duplicate JSON key") != std::string::npos;
    }
    require_true(caught_dup, "duplicate key in otherwise-valid tokenizer.json must fail");

    char arg0[] = "test_neomme_tokenizer";
    char arg1[] = "--probe-encode";
    char* short_argv[] = {arg0, arg1, nullptr};
    bool caught_short_probe = false;
    try {
        (void)run_probe(2, short_argv);
    } catch (const std::invalid_argument& e) {
        caught_short_probe =
            std::string(e.what()).find("Usage: --probe-encode") != std::string::npos;
    }
    require_true(caught_short_probe,
                 "incomplete --probe-encode invocation must fail with Usage invalid_argument");

    json bad_dup_vocab_id = base;
    bad_dup_vocab_id["model"]["vocab"]["z"] = bad_dup_vocab_id["model"]["vocab"]["y"];
    const std::string s_dup_id = bad_dup_vocab_id.dump();
    bool caught_dup_id = false;
    try {
        (void)NeoMMETokenizer::from_json_bytes(s_dup_id.data(), s_dup_id.size());
    } catch (const std::exception& e) {
        caught_dup_id = std::string(e.what()).find("duplicate base vocab id") != std::string::npos;
    }
    require_true(caught_dup_id, "duplicate vocabulary ID must fail with duplicate-id diagnostic");

    json bad_ver = base;
    bad_ver["version"] = "2.0";
    const std::string s_ver = bad_ver.dump();
    require_throws([&] { (void)NeoMMETokenizer::from_json_bytes(s_ver.data(), s_ver.size()); },
                   "wrong version must fail");

    json bad_regex = base;
    bad_regex["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = true;
    const std::string s_regex = bad_regex.dump();
    require_throws([&] { (void)NeoMMETokenizer::from_json_bytes(s_regex.data(), s_regex.size()); },
                   "use_regex=true must fail");

    json bad_added_merge = base;
    const int da_id = static_cast<int>(bad_added_merge["model"]["vocab"].size());
    bad_added_merge["model"]["vocab"]["<doc>a"] = da_id;
    bad_added_merge["added_tokens"].push_back({{"id", da_id},
                                               {"content", "<doc>a"},
                                               {"single_word", false},
                                               {"lstrip", false},
                                               {"rstrip", false},
                                               {"normalized", false},
                                               {"special", true}});
    bad_added_merge["model"]["merges"].push_back(json::array({"<doc>", "a"}));
    const std::string s_am = bad_added_merge.dump();
    bool caught_added_merge = false;
    try {
        (void)NeoMMETokenizer::from_json_bytes(s_am.data(), s_am.size());
    } catch (const std::exception& e) {
        caught_added_merge =
            std::string(e.what()).find("references an added token") != std::string::npos;
    }
    require_true(caught_added_merge,
                 "merge referencing added_token must fail with added-token diagnostic");

    // 5. Empty merge table preserves every byte token of multi-byte chunks ("hi").
    json no_merges = base;
    no_merges["model"]["merges"] = json::array();
    const std::string s_nm = no_merges.dump();
    const auto tok_nm = NeoMMETokenizer::from_json_bytes(s_nm.data(), s_nm.size());
    const auto hi = tok_nm.encode("hi", 16U);
    require_true(hi.size() == 2U && hi[0].id == tok_nm.token_id("h") &&
                     hi[1].id == tok_nm.token_id("i") && hi[0].byte_begin == 0 &&
                     hi[0].byte_end == 1 && hi[1].byte_begin == 1 && hi[1].byte_end == 2,
                 "empty merge table dropped trailing tokens");

    // 6. Reject non-null truncation, padding, and BPE dropout.
    for (const char* top_key : {"truncation", "padding"}) {
        json bad_top = base;
        bad_top[top_key] = json::object();
        const std::string s_bt = bad_top.dump();
        require_throws([&] { (void)NeoMMETokenizer::from_json_bytes(s_bt.data(), s_bt.size()); },
                       "non-null truncation/padding must fail");
    }
    json bad_drop = base;
    bad_drop["model"]["dropout"] = 0.1;
    const std::string s_bd = bad_drop.dump();
    require_throws([&] { (void)NeoMMETokenizer::from_json_bytes(s_bd.data(), s_bd.size()); },
                   "non-null BPE dropout must fail");

    // 7. Long added token does not inflate plain-span BPE byte budget (hits pre-allocation guard).
    json long_added = no_merges;
    long_added["model"]["vocab"].erase("abc");
    long_added["model"]["vocab"].erase("ab");
    long_added["model"]["vocab"].erase("12");
    const int long_id = static_cast<int>(long_added["model"]["vocab"].size());
    const std::string long_tag(32U, 'Z');
    long_added["added_tokens"].push_back({{"id", long_id},
                                          {"content", long_tag},
                                          {"single_word", false},
                                          {"lstrip", false},
                                          {"rstrip", false},
                                          {"normalized", false},
                                          {"special", true}});
    const std::string s_la = long_added.dump();
    const auto tok_la = NeoMMETokenizer::from_json_bytes(s_la.data(), s_la.size());
    require_true(tok_la.encode(long_tag, 2U).size() == 1U,
                 "long added token must fit 1-token budget");
    bool hit_prealloc_guard = false;
    try {
        (void)tok_la.encode("abcdef", 2U);
    } catch (const std::exception& e) {
        hit_prealloc_guard = std::string(e.what()).find("token byte bound") != std::string::npos;
    }
    require_true(hit_prealloc_guard,
                 "over-budget plain span did not hit pre-allocation max_base_token_bytes guard");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1)
            return run_probe(argc, argv);
        run_unit_tests();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
