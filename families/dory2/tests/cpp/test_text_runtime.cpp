/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dory2/runtime/sampler.h"
#include "families/dory2/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using nlohmann::json;
using trtmc::dory2::create_sampler;
using trtmc::dory2::SamplingParams;
using trtmc::dory2::tekken_pre_tokenize;
using trtmc::dory2::Tokenizer;

constexpr std::string_view kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|)"
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|)"
    R"(\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

void check(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error("FAILED: " + message);
}

std::string utf8_cp(char32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

json make_tokenizer_json() {
    json vocab = json::object();
    std::vector<std::string> alpha(256);
    int shifted = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool printable =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const char32_t cp =
            printable ? static_cast<char32_t>(byte) : static_cast<char32_t>(256 + shifted++);
        alpha[static_cast<std::size_t>(byte)] = utf8_cp(cp);
    }

    vocab["<s>"] = 0;
    vocab["</s>"] = 1;
    vocab["<think>"] = 2;
    vocab["</think>"] = 3;
    std::int32_t next_id = 4;
    for (int byte = 0; byte < 256; ++byte)
        vocab[alpha[static_cast<std::size_t>(byte)]] = next_id++;

    const std::string sp = alpha[' '];
    vocab["he"] = next_id++;
    vocab["ll"] = next_id++;
    vocab["hell"] = next_id++;
    vocab["hello"] = next_id++;
    vocab[sp + "w"] = next_id++;
    vocab[sp + "wo"] = next_id++;
    vocab[sp + "world"] = next_id++;

    json added = json::array();
    auto add_tok = [&](std::int32_t id, const std::string& content, bool special) {
        added.push_back({{"id", id},
                         {"content", content},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", special}});
    };
    add_tok(0, "<s>", true);
    add_tok(1, "</s>", true);
    add_tok(2, "<think>", false);
    add_tok(3, "</think>", false);

    json merges = json::array({
        "h e",
        "l l",
        "he ll",
        "hell o",
        sp + " w",
        sp + "w o",
    });

    json pre_tok = {
        {"type", "Sequence"},
        {"pretokenizers", json::array({
                              {{"type", "Split"},
                               {"pattern", {{"Regex", std::string(kTekkenPattern)}}},
                               {"behavior", "Isolated"},
                               {"invert", false}},
                              {{"type", "ByteLevel"},
                               {"add_prefix_space", false},
                               {"trim_offsets", true},
                               {"use_regex", false}},
                          })},
    };

    return {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer", pre_tok},
        {"post_processor", nullptr},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", true},
          {"vocab", vocab},
          {"merges", merges}}},
    };
}

void test_pre_tokenizer() {
    const std::string text = "Hello, world! 2026\n\n  foo   bar";
    const auto spans = tekken_pre_tokenize(text);
    std::vector<std::string> pieces;
    for (const auto& [b, e] : spans)
        pieces.emplace_back(text.substr(b, e - b));
    const std::vector<std::string> expected = {
        "Hello", ",", " world", "!", " ", "2", "0", "2", "6", "\n\n", " ", " foo", "  ", " bar",
    };
    check(pieces == expected, "Tekken pre-tokenizer split mismatch");

    // Verify Unicode letters, combining marks, and CJK split without error.
    const std::string multi = "caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD 123";
    const auto multi_spans = tekken_pre_tokenize(multi);
    std::size_t covered = 0;
    for (const auto& [b, e] : multi_spans) {
        check(b == covered && e > b, "contiguous spans");
        covered = e;
    }
    check(covered == multi.size(), "full UTF-8 coverage");

    bool threw = false;
    try {
        (void)tekken_pre_tokenize(std::string("\xFF\xFE"));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "invalid UTF-8 must throw");
}

void test_tokenizer_encode_decode() {
    const auto root = make_tokenizer_json();
    const auto tok = Tokenizer::create(root.dump());
    check(tok->vocab_size() == 267, "expected vocab size");
    check(tok->is_special(0) && tok->is_special(1), "BOS/EOS are special");
    check(!tok->is_special(2) && !tok->is_special(3), "think tags are non-special added tokens");

    const std::string prompt = "<s><think>hello world</think></s>";
    const auto ids = tok->encode(prompt, 32);
    // <s>(0), <think>(2), "hello"(263), " world"(266 via ignore_merges whole-piece hit),
    // </think>(3), </s>(1)
    check(ids.size() == 6, "expected 6 tokens with whole-piece ignore_merges");
    check(ids[0] == 0 && ids[1] == 2 && ids[4] == 3 && ids[5] == 1, "added token IDs");
    // decode skips special tokens (<s>, </s>) but keeps non-special added tokens (<think>,
    // </think>).
    check(tok->decode(ids) == "<think>hello world</think>", "decode round-trip with added tokens");

    // Partial UTF-8 byte decodes lossily to U+FFFD rather than crashing.
    const auto bad_utf8_id =
        root["model"]["vocab"].at(utf8_cp(0x0100 + 33 + 0)).get<std::int32_t>();
    (void)bad_utf8_id;
    const auto ff_ids = tok->encode("\xC3\xA9", 8);
    check(tok->decode({ff_ids[0]}) == "\xEF\xBF\xBD", "truncated UTF-8 decodes to U+FFFD");

    // Exceeding max_tokens must throw.
    bool budget_threw = false;
    try {
        (void)tok->encode("hello world 1 2 3 4", 3);
    } catch (const std::invalid_argument&) {
        budget_threw = true;
    }
    check(budget_threw, "budget overflow must throw");

    // Invalid contract must throw.
    auto bad_root = root;
    bad_root["model"]["ignore_merges"] = false;
    bool contract_threw = false;
    try {
        (void)Tokenizer::create(bad_root.dump());
    } catch (const std::invalid_argument&) {
        contract_threw = true;
    }
    check(contract_threw, "ignore_merges=false must be rejected");
}

void test_sampler() {
    SamplingParams greedy{};
    greedy.temperature = 0.0;
    greedy.eos_token_ids = {1, 2};
    const float logits[] = {0.1F, 2.5F, 1.3F, -0.4F};
    auto s_greedy = create_sampler(greedy);
    const auto r = s_greedy->sample(logits, 4, greedy);
    check(r.token_id == 1 && r.is_eos, "greedy argmax + EOS");

    SamplingParams stoch{};
    stoch.temperature = 0.8;
    stoch.top_k = 3;
    stoch.top_p = 0.9;
    stoch.min_p = 0.05;
    stoch.seed = 12345;
    stoch.eos_token_ids = {1};
    auto s1 = create_sampler(stoch);
    auto s2 = create_sampler(stoch);
    for (int step = 0; step < 10; ++step) {
        const auto a = s1->sample(logits, 4, stoch);
        const auto b = s2->sample(logits, 4, stoch);
        check(a.token_id == b.token_id && a.is_eos == b.is_eos, "seeded sampler determinism");
        check(a.token_id >= 0 && a.token_id < 4, "sampled token in range");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "probe") {
            std::ifstream in(argv[2], std::ios::binary);
            if (!in)
                throw std::runtime_error(std::string("failed to open ") + argv[2]);
            std::ostringstream ss;
            ss << in.rdbuf();
            const auto tok = Tokenizer::create(ss.str());
            const std::string text(argv[3]);
            const auto ids = tok->encode(text, 65536);
            const auto decoded = tok->decode(ids);
            json out = {{"ids", ids}, {"decoded", decoded}};
            std::cout << out.dump() << '\n';
            return 0;
        }
        test_pre_tokenizer();
        test_tokenizer_encode_decode();
        test_sampler();
        std::cout << "test_dory2_text_runtime: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
