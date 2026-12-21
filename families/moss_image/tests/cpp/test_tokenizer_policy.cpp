/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/tokenizer.h"

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

// Standard GPT-2 ByteLevel BPE 256-byte bijection (MIT; see NOTICE).
std::string byte_symbol(int b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    int cp = b;
    if (!direct) {
        int extra = 0;
        for (int i = 0; i < b; ++i) {
            const bool d =
                (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
            if (!d)
                ++extra;
        }
        cp = 256 + extra;
    }
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

nlohmann::json make_added(int id, std::string content, bool special) {
    return {{"id", id},
            {"content", std::move(content)},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"normalized", false},
            {"special", special}};
}

std::string build_minimal_tokenizer_json() {
    nlohmann::json vocab = nlohmann::json::object();
    int id = 0;
    for (int b = 0; b < 256; ++b)
        vocab[byte_symbol(b)] = id++;
    vocab["ab"] = id++;
    vocab["bc"] = id++;
    vocab["abc"] = id++;
    nlohmann::json merges = nlohmann::json::array({
        nlohmann::json::array({"b", "c"}),
        nlohmann::json::array({"a", "bc"}),
        nlohmann::json::array({"a", "b"}),
    });
    nlohmann::json added = nlohmann::json::array({
        make_added(id, "<|im_start|>", true),
        make_added(id + 1, "<|im_end|>", true),
        make_added(id + 2, "<think>", false),
    });
    nlohmann::json root = {
        {"version", "1.0"},
        {"normalizer", {{"type", "NFC"}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           nlohmann::json::array(
               {{{"type", "Split"},
                 {"pattern",
                  {{"Regex",
                    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re"}}},
                 {"behavior", "Isolated"},
                 {"invert", false}},
                {{"type", "ByteLevel"},
                 {"add_prefix_space", false},
                 {"trim_offsets", true},
                 {"use_regex", false}}})}}},
        {"post_processor",
         {{"type", "ByteLevel"},
          {"add_prefix_space", false},
          {"trim_offsets", false},
          {"use_regex", false}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}},
        {"added_tokens", added},
    };
    return root.dump();
}

} // namespace

int main() {
    using namespace trtmc::moss_image;

    if (format_chat_prompt("  hello \n\t ") !=
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n")
        throw std::runtime_error("format_chat_prompt did not trim whitespace");
    if (format_chat_prompt("") != "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n")
        throw std::runtime_error("format_chat_prompt empty prompt mismatch");

    bool rejected_utf8 = false;
    try {
        (void)format_chat_prompt("\xE2\x82");
    } catch (const std::invalid_argument& e) {
        rejected_utf8 = std::string_view(e.what()).find("valid UTF-8") != std::string_view::npos;
    }
    if (!rejected_utf8)
        throw std::runtime_error("format_chat_prompt must reject invalid UTF-8");

    bool rejected_tool = false;
    try {
        (void)format_chat_prompt("<tool_response>x</tool_response>");
    } catch (const std::invalid_argument&) {
        rejected_tool = true;
    }
    if (!rejected_tool)
        throw std::runtime_error("format_chat_prompt must reject tool_response-only user turn");

    const std::string json_str = build_minimal_tokenizer_json();
    Qwen3BpeTokenizer tok(json_str, 512);
    // Merge rank 0 ("b"+"c"->"bc") then rank 1 ("a"+"bc"->"abc") must produce single id 258.
    const auto ids = tok.encode("abc");
    if (ids != std::vector<int32_t>{258})
        throw std::runtime_error("BPE merge rank priority failed");

    // Truncation bound check on chat prompt.
    const auto truncated = tok.encode_chat_prompt("abc", 3);
    if (truncated.size() != 3 || truncated[0] != 259)
        throw std::runtime_error("encode_chat_prompt truncation or added token mismatch");

    // Budget-bounded chat encoding on an overlong prompt matches the full prefix.
    std::string long_prompt;
    for (int i = 0; i < 600; ++i)
        long_prompt += "abc ";
    const auto bounded = tok.encode_chat_prompt(long_prompt, 16);
    const auto full_chat = tok.encode(format_chat_prompt(long_prompt));
    if (bounded.size() != 16 || full_chat.size() < bounded.size() ||
        !std::equal(bounded.begin(), bounded.end(), full_chat.begin()))
        throw std::runtime_error("bounded encode_chat_prompt prefix mismatch");

    // Raw NUL byte in tokenizer.json must be rejected.
    bool rejected_nul = false;
    try {
        std::string with_nul = json_str;
        with_nul.push_back('\0');
        with_nul += "trailing";
        (void)Qwen3BpeTokenizer(with_nul, 512);
    } catch (const std::invalid_argument&) {
        rejected_nul = true;
    }
    if (!rejected_nul)
        throw std::runtime_error("tokenizer must reject raw NUL bytes");

    // Duplicate JSON keys inside an otherwise valid tokenizer.json must be rejected with
    // the duplicate-key diagnostic.
    bool rejected_dup = false;
    try {
        const auto brace = json_str.find('{');
        const std::string dup =
            json_str.substr(0, brace + 1) + R"("version":"1.0",)" + json_str.substr(brace + 1);
        (void)Qwen3BpeTokenizer(dup, 512);
    } catch (const std::invalid_argument& ex) {
        rejected_dup = std::string(ex.what()).find("duplicate") != std::string::npos;
    }
    if (!rejected_dup)
        throw std::runtime_error("tokenizer must reject duplicate JSON keys with diagnostic");

    // Sparse base vocab IDs must be rejected.
    bool rejected_sparse = false;
    try {
        auto parsed = nlohmann::json::parse(json_str);
        parsed["model"]["vocab"]["abc"] = 350;
        (void)Qwen3BpeTokenizer(parsed.dump(), 512);
    } catch (const std::invalid_argument&) {
        rejected_sparse = true;
    }
    if (!rejected_sparse)
        throw std::runtime_error("tokenizer must reject sparse base vocab IDs");

    // Non-contiguous new added_token IDs must be rejected.
    bool rejected_gap = false;
    try {
        auto parsed = nlohmann::json::parse(json_str);
        parsed["added_tokens"].push_back(make_added(300, "<|gap|>", false));
        (void)Qwen3BpeTokenizer(parsed.dump(), 512);
    } catch (const std::invalid_argument&) {
        rejected_gap = true;
    }
    if (!rejected_gap)
        throw std::runtime_error("tokenizer must reject non-contiguous added_token IDs");

    // Out-of-order new added_token IDs preserving the contiguous set must be rejected.
    bool rejected_swap = false;
    try {
        auto parsed = nlohmann::json::parse(json_str);
        std::swap(parsed["added_tokens"][0], parsed["added_tokens"][1]);
        (void)Qwen3BpeTokenizer(parsed.dump(), 512);
    } catch (const std::invalid_argument&) {
        rejected_swap = true;
    }
    if (!rejected_swap)
        throw std::runtime_error("tokenizer must reject out-of-order added_token IDs");

    // Required chat marker present only in base vocab (missing from added_tokens) must be rejected.
    bool rejected_missing_marker = false;
    try {
        auto parsed = nlohmann::json::parse(json_str);
        parsed["added_tokens"].erase(parsed["added_tokens"].begin());
        parsed["model"]["vocab"]["<|im_start|>"] = 259;
        parsed["added_tokens"][0]["id"] = 260;
        parsed["added_tokens"][1]["id"] = 261;
        (void)Qwen3BpeTokenizer(parsed.dump(), 512);
    } catch (const std::invalid_argument& ex) {
        rejected_missing_marker =
            std::string(ex.what()).find("missing required added_token") != std::string::npos;
    }
    if (!rejected_missing_marker)
        throw std::runtime_error("tokenizer must reject chat marker missing from added_tokens");

    // Overlong (>64 byte) added_token must be rejected.
    bool rejected_overlong = false;
    try {
        auto parsed = nlohmann::json::parse(json_str);
        parsed["added_tokens"].push_back(make_added(262, std::string(65, 'x'), false));
        (void)Qwen3BpeTokenizer(parsed.dump(), 512);
    } catch (const std::invalid_argument& ex) {
        rejected_overlong =
            std::string(ex.what()).find("added_token out of range") != std::string::npos;
    }
    if (!rejected_overlong)
        throw std::runtime_error("tokenizer must reject overlong added_token");

    // Duplicate BPE pair keeps its last rank (matching HF tokenizers BPEBuilder):
    // merges ["a","b"], ["b","c"], ["a","b"] give ("b","c") rank 1 < ("a","b") rank 2,
    // so "abc" merges to ["a", "bc"] -> {97, 257}.
    {
        auto parsed = nlohmann::json::parse(json_str);
        parsed["model"]["merges"] = nlohmann::json::array({
            nlohmann::json::array({"a", "b"}),
            nlohmann::json::array({"b", "c"}),
            nlohmann::json::array({"a", "b"}),
        });
        Qwen3BpeTokenizer dup_merge_tok(parsed.dump(), 512);
        const auto dup_ids = dup_merge_tok.encode("abc");
        if (dup_ids != std::vector<int32_t>{static_cast<int32_t>('a'), 257})
            throw std::runtime_error("duplicate BPE merge must use last rank");
    }

    // Added token content collision with a different base vocab ID must be rejected.
    bool rejected_collision = false;
    try {
        auto parsed = nlohmann::json::parse(json_str);
        parsed["added_tokens"].push_back(make_added(262, "a", false));
        (void)Qwen3BpeTokenizer(parsed.dump(), 512);
    } catch (const std::invalid_argument&) {
        rejected_collision = true;
    }
    if (!rejected_collision)
        throw std::runtime_error("tokenizer must reject added_token colliding with base vocab");

    // Added tokens remain separate from base BPE: literal matches emit added id while
    // ordinary UTF-8 text and merges continue using base_vocab (including exact UTF-8 bytes
    // 0xC3 0xA9 for 'é').
    const auto mixed = tok.encode("<|im_start|>abc café");
    const std::vector<int32_t> expected_mixed = {
        259,  // <|im_start|>
        258,  // abc
        0x20, // ' '
        'c',  // 'c'
        'a',  // 'a'
        'f',  // 'f'
        0xC3, // UTF-8 lead byte of U+00E9
        0xA9, // UTF-8 trail byte of U+00E9
    };
    if (mixed != expected_mixed)
        throw std::runtime_error("added token literal matching broke ordinary BPE UTF-8 encoding");

    // Trie matcher handles a large added vocabulary (10,000 tokens) on a 64 KiB prompt
    // with exact leftmost-longest selection.
    {
        auto parsed = nlohmann::json::parse(json_str);
        int32_t next_id = 262;
        parsed["added_tokens"].push_back(make_added(next_id++, "<|tok_1|>", false));
        const int32_t long_id = next_id++;
        parsed["added_tokens"].push_back(make_added(long_id, "<|tok_1|>LONG", false));
        for (int i = 0; i < 10000; ++i) {
            parsed["added_tokens"].push_back(
                make_added(next_id++, "<|extra_" + std::to_string(i) + "|>", false));
        }
        Qwen3BpeTokenizer big_tok(parsed.dump(), next_id + 16);
        std::string large_prompt(65536, 'a');
        large_prompt.replace(0, 13, "<|tok_1|>LONG");
        const auto large_ids = big_tok.encode(large_prompt);
        if (large_ids.size() != 65524 || large_ids[0] != long_id || large_ids[1] != 'a')
            throw std::runtime_error("large added_tokens trie leftmost-longest match failed");
    }

    // Leftmost priority across overlapping added tokens at different offsets:
    // "ab" starts at offset 0 while longer "bcde" starts at offset 1, so "abcde"
    // must emit the added token for "ab" followed by ordinary BPE for "cde".
    {
        auto parsed = nlohmann::json::parse(json_str);
        const int32_t ab_id = parsed["model"]["vocab"]["ab"].get<int32_t>();
        const int32_t bcde_id = 262;
        parsed["added_tokens"].push_back(make_added(ab_id, "ab", false));
        parsed["added_tokens"].push_back(make_added(bcde_id, "bcde", false));
        Qwen3BpeTokenizer overlap_tok(parsed.dump(), 512);
        const auto overlap_ids = overlap_tok.encode("abcde");
        const std::vector<int32_t> expected_overlap = {ab_id, 'c', 'd', 'e'};
        if (overlap_ids != expected_overlap)
            throw std::runtime_error("added_tokens leftmost-over-longest offset priority failed");
        const auto prefixed_ids = overlap_tok.encode("xabcde");
        const std::vector<int32_t> expected_prefixed = {'x', ab_id, 'c', 'd', 'e'};
        if (prefixed_ids != expected_prefixed)
            throw std::runtime_error("added_tokens leftmost priority after prefix failed");
    }
}
