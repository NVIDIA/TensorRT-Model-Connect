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

    // Non-special added tokens follow Hugging Face ByteLevel decoding: tokens whose characters
    // all lie in the ByteLevel alphabet decode as bytes, while tokens containing any non-ByteLevel
    // character are preserved verbatim as a whole token.
    {
        auto added_root = make_tokenizer_json();
        std::int32_t next_id = static_cast<std::int32_t>(added_root["model"]["vocab"].size());
        auto register_added = [&](const std::string& content) {
            std::int32_t id = 0;
            if (added_root["model"]["vocab"].contains(content)) {
                id = added_root["model"]["vocab"].at(content).get<std::int32_t>();
            } else {
                id = next_id++;
                added_root["model"]["vocab"][content] = id;
            }
            added_root["added_tokens"].push_back({{"id", id},
                                                  {"content", content},
                                                  {"single_word", false},
                                                  {"lstrip", false},
                                                  {"rstrip", false},
                                                  {"normalized", false},
                                                  {"special", false}});
            return id;
        };
        const auto id_e_acute = register_added("\xC3\xA9");   // U+00E9 -> byte 0xE9 -> U+FFFD
        const auto id_space_sym = register_added("\xC4\xA0"); // U+0120 'Ġ' -> ' '
        const auto id_pure_bl = register_added("a\xC4\xA0"
                                               "b");                    // "aĠb" -> "a b"
        const auto id_cjk = register_added("\xE4\xBD\xA0\xE5\xA5\xBD"); // non-ByteLevel -> verbatim
        const auto id_mixed_a = register_added("a\xC4\xA0\xE4\xBD\xA0");    // "aĠ你" -> "aĠ你"
        const auto id_mixed_b = register_added("\xE4\xBD\xA0\xC3\xA9");     // "你é" -> "你é"
        const auto id_mixed_c = register_added("\xC4\xA0\xF0\x9F\x9A\x80"); // "Ġ🚀" -> "Ġ🚀"
        const auto id_utf8_hi = register_added("\xC3\x83");                 // U+00C3 -> byte 0xC3
        const auto id_utf8_lo = register_added("\xC2\xA9");                 // U+00A9 -> byte 0xA9
        const auto added_tok = Tokenizer::create(added_root.dump());
        check(added_tok->decode({id_e_acute}) == "\xEF\xBF\xBD",
              "non-special added U+00E9 must ByteLevel-decode to U+FFFD");
        check(added_tok->decode({id_space_sym}) == " ",
              "non-special added U+0120 must ByteLevel-decode to space");
        check(added_tok->decode({id_pure_bl}) == "a b",
              "non-special added pure ByteLevel token must decode");
        check(added_tok->decode({id_cjk}) == "\xE4\xBD\xA0\xE5\xA5\xBD",
              "non-special added non-ByteLevel CJK token must pass through");
        check(added_tok->decode({id_mixed_a}) == "a\xC4\xA0\xE4\xBD\xA0",
              "mixed ByteLevel+CJK added token must be preserved verbatim");
        check(added_tok->decode({id_mixed_b}) == "\xE4\xBD\xA0\xC3\xA9",
              "mixed CJK+ByteLevel added token must be preserved verbatim");
        check(added_tok->decode({id_mixed_c}) == "\xC4\xA0\xF0\x9F\x9A\x80",
              "mixed ByteLevel+emoji added token must be preserved verbatim");
        check(added_tok->decode({id_utf8_hi, id_utf8_lo}) == "\xC3\xA9",
              "adjacent pure ByteLevel added tokens must compose UTF-8");
        check(added_tok->decode({id_utf8_hi, id_mixed_a, id_utf8_lo}) == "\xEF\xBF\xBD"
                                                                         "a\xC4\xA0\xE4\xBD\xA0"
                                                                         "\xEF\xBF\xBD",
              "mixed added token must flush pending ByteLevel bytes before verbatim output");
    }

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

    // top_k=1 must honor top_k even when top_p is enabled (never sample non-top tokens).
    SamplingParams topk1_topp{};
    topk1_topp.temperature = 1.0;
    topk1_topp.top_k = 1;
    topk1_topp.top_p = 0.9;
    topk1_topp.seed = 7;
    topk1_topp.eos_token_ids = {1};
    const float close_logits[] = {1.0F, 1.05F, 1.02F, 1.01F};
    auto s_k1 = create_sampler(topk1_topp);
    for (int step = 0; step < 100; ++step) {
        const auto res = s_k1->sample(close_logits, 4, topk1_topp);
        check(res.token_id == 1 && res.is_eos, "top_k=1 with top_p<1 must always pick argmax");
    }

    // top_k=0 selects the full vocabulary for nucleus sampling.
    SamplingParams topk0_topp{};
    topk0_topp.temperature = 1.0;
    topk0_topp.top_k = 0;
    topk0_topp.top_p = 0.95;
    topk0_topp.seed = 123;
    auto s_k0 = create_sampler(topk0_topp);
    bool saw_non_argmax = false;
    for (int step = 0; step < 100; ++step) {
        const auto res = s_k0->sample(close_logits, 4, topk0_topp);
        check(res.token_id >= 0 && res.token_id < 4, "top_k=0 token in range");
        if (res.token_id != 1)
            saw_non_argmax = true;
    }
    check(saw_non_argmax, "top_k=0 with top_p<1 should sample across full vocabulary");

    // top_k=2 with top_p=0.99 must restrict candidates to only the top-2 tokens (1 and 2).
    SamplingParams topk2_topp{};
    topk2_topp.temperature = 1.0;
    topk2_topp.top_k = 2;
    topk2_topp.top_p = 0.99;
    topk2_topp.seed = 99;
    auto s_k2 = create_sampler(topk2_topp);
    for (int step = 0; step < 100; ++step) {
        const auto res = s_k2->sample(close_logits, 4, topk2_topp);
        check(res.token_id == 1 || res.token_id == 2, "top_k=2 must keep only top-2 tokens");
    }

    // Negative seed uses random entropy without throwing.
    SamplingParams entropy{};
    entropy.temperature = 1.0;
    entropy.top_k = 0;
    entropy.top_p = 1.0;
    entropy.seed = -1;
    auto s_ent = create_sampler(entropy);
    const auto ent_res = s_ent->sample(close_logits, 4, entropy);
    check(ent_res.token_id >= 0 && ent_res.token_id < 4, "negative seed sample in range");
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
