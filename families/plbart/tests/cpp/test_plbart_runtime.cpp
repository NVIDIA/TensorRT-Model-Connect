/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/plbart/runtime/bundle_json.h"
#include "families/plbart/runtime/decode.h"
#include "families/plbart/runtime/runtime_config.h"
#include "families/plbart/runtime/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

std::string sample_tokenizer_json() {
    nlohmann::json j = {
        {"fairseq_offset", 1},
        {"vocab_size", 16},
        {"bos_token_id", 0},
        {"pad_token_id", 1},
        {"eos_token_id", 2},
        {"unk_token_id", 3},
        {"add_dummy_prefix", true},
        {"remove_extra_whitespaces", true},
        {"escape_whitespaces", true},
        {"clean_up_tokenization_spaces", true},
        {"precompiled_charsmap", ""},
        {"suffix_tokens", {2}},
        {"special_tokens",
         {
             {{"token", "<s>"}, {"id", 0}},
             {{"token", "<pad>"}, {"id", 1}},
             {{"token", "</s>"}, {"id", 2}},
             {{"token", "<unk>"}, {"id", 3}},
             {{"token", "__java__"}, {"id", 12}},
             {{"token", "__python__"}, {"id", 13}},
             {{"token", "__en_XX__"}, {"id", 14}},
             {{"token", "<mask>"}, {"id", 15}},
         }},
        {"pieces", nlohmann::json::array({
                       nlohmann::json::array({"<unk>", 0.0}),
                       nlohmann::json::array({"<s>", 0.0}),
                       nlohmann::json::array({"</s>", 0.0}),
                       nlohmann::json::array({"\xE2\x96\x81", -10.0}),
                       nlohmann::json::array({"a", -1.0}),
                       nlohmann::json::array({"b", -2.0}),
                       nlohmann::json::array({"ab", -0.5}),
                       nlohmann::json::array({"\xE2\x96\x81"
                                              "ab",
                                              -0.2}),
                       nlohmann::json::array({"\xE2\x96\x81.", -3.0}),
                       nlohmann::json::array({"\xE2\x96\x81n", -4.0}),
                       nlohmann::json::array({"'t", -5.0}),
                   })},
    };
    return j.dump();
}

void test_runtime_config() {
    const std::string valid = R"({
        "d_model": 768,
        "vocab_size": 50005,
        "capacity": 1024,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 0,
        "forced_eos_token_id": 2,
        "default_new_tokens": 20
    })";
    const auto cfg = trtmc::plbart::parse_runtime_config(valid);
    check(cfg.d_model == 768 && cfg.vocab_size == 50005 && cfg.capacity == 1024,
          "valid config geometry mismatch");
    check(cfg.forced_eos_token_id.has_value() && *cfg.forced_eos_token_id == 2,
          "forced_eos_token_id mismatch");

    const std::string no_forced = R"({
        "d_model": 16,
        "vocab_size": 16,
        "capacity": 8,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 0,
        "forced_eos_token_id": null,
        "default_new_tokens": 8
    })";
    check(!trtmc::plbart::parse_runtime_config(no_forced).forced_eos_token_id.has_value(),
          "null forced_eos_token_id should be empty");

    check(trtmc::plbart::parse_bundle_json(R"({"a":1,"b":2})").at("b").get<int>() == 2,
          "valid bundle json failed");
    expect_throws([&] { (void)trtmc::plbart::parse_bundle_json(R"({"a":1,"a":2})"); },
                  "duplicate key in bundle json must fail");
    expect_throws([&] { (void)trtmc::plbart::parse_bundle_json(std::string("{\"a\":1}\0", 8)); },
                  "embedded NUL in bundle json must fail");

    const std::string dup_full = R"({
        "d_model": 768,
        "d_model": 768,
        "vocab_size": 50005,
        "capacity": 1024,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 0,
        "forced_eos_token_id": 2,
        "default_new_tokens": 20
    })";
    expect_throws([&] { (void)trtmc::plbart::parse_runtime_config(dup_full); },
                  "duplicate key in complete runtime config must fail");
    expect_throws(
        [&] {
            (void)trtmc::plbart::parse_runtime_config(
                R"({"d_model":16.5,"vocab_size":16,"capacity":8,"bos_token_id":0,"pad_token_id":1,"eos_token_id":2,"decoder_start_token_id":0,"forced_eos_token_id":2,"default_new_tokens":4})");
        },
        "float width must fail");
    expect_throws(
        [&] {
            (void)trtmc::plbart::parse_runtime_config(
                R"({"d_model":16,"vocab_size":16,"capacity":8,"bos_token_id":0,"pad_token_id":0,"eos_token_id":2,"decoder_start_token_id":0,"forced_eos_token_id":2,"default_new_tokens":4})");
        },
        "duplicate special token ids must fail");
}

void test_tokenizer() {
    trtmc::plbart::Tokenizer tok(sample_tokenizer_json(), 16);

    // "ab" -> normalized "▁ab" -> merges ("a","b") -> "ab" (-0.5) then ("▁","ab") -> "▁ab" (-0.2)
    // -> SP 7 -> fairseq 8
    const auto ids = tok.encode("ab <mask> ab", 16);
    check((ids == std::vector<std::int32_t>{8, 15, 8, 2}), "BPE merge + special token failed");
    check(tok.decode(ids, true) == "ab ab", "decode skip special failed");
    check(tok.decode(ids, false) == "ab<mask> ab</s>", "decode keep special failed");

    // Empty and whitespace-only inputs yield only suffix [eos].
    check((tok.encode("", 16) == std::vector<std::int32_t>{2}), "empty encode failed");
    check((tok.encode("   ", 16) == std::vector<std::int32_t>{2}), "space encode failed");

    // Consecutive unknown characters collapse into a single <unk> (3).
    const auto unk_ids = tok.encode("xyz", 16);
    check((unk_ids == std::vector<std::int32_t>{4, 3, 2}), "consecutive UNK collapse failed");

    // Malformed UTF-8 (truncated 3-byte sequence) must not crash or over-read.
    const std::string bad_utf8 = std::string("a") + "\xE2\x96" + "b";
    const auto bad_ids = tok.encode(bad_utf8, 16);
    check(!bad_ids.empty() && bad_ids.back() == 2, "malformed UTF-8 encode failed");

    // clean_up_tokenization removes spaces before '.' and "n't".
    const auto cleanup = tok.decode({8, 9, 10, 11}, true);
    check(cleanup == "ab.n't", "clean_up_tokenization failed");

    // Capacity and out-of-range checks.
    expect_throws([&] { (void)tok.encode("ab ab ab", 2); }, "capacity overflow must fail");
    expect_throws([&] { (void)tok.decode({-1}); }, "negative token id must fail");
    expect_throws([&] { (void)tok.decode({16}); }, "out-of-range token id must fail");

    // Tokenizer must cover every model vocab ID with no gaps or smaller declared vocab.
    expect_throws([&] { (void)trtmc::plbart::Tokenizer(sample_tokenizer_json(), 17); },
                  "smaller tokenizer vocab than model vocab must fail");
    auto gapped = nlohmann::json::parse(sample_tokenizer_json());
    gapped["vocab_size"] = 17;
    expect_throws([&] { (void)trtmc::plbart::Tokenizer(gapped.dump(), 17); },
                  "unmapped gap id must fail");
}

void test_greedy_generate() {
    std::vector<float> step0 = {-1.0f, -1.0f, -1.0f, 5.0f, 1.0f};
    std::vector<float> step1 = {-1.0f, -1.0f, 9.0f, 1.0f, 1.0f};
    std::size_t calls = 0;
    const auto out = trtmc::plbart::greedy_generate(
        0, 2, 2, 4, 5, [&](const std::vector<std::int32_t>& prefix) -> trtmc::Span<const float> {
            ++calls;
            if (prefix.size() == 1)
                return {step0.data(), step0.size()};
            return {step1.data(), step1.size()};
        });
    check(calls == 2 && (out == std::vector<std::int32_t>{3, 2}), "greedy stop on eos failed");

    // Forced EOS when max_new_tokens == 1 matches Transformers ForcedEOSTokenLogitsProcessor.
    calls = 0;
    const auto forced = trtmc::plbart::greedy_generate(
        0, 2, 2, 1, 5, [&](const std::vector<std::int32_t>&) -> trtmc::Span<const float> {
            ++calls;
            return {step0.data(), step0.size()};
        });
    check(calls == 0 && (forced == std::vector<std::int32_t>{2}), "forced eos at step 1 failed");

    // Without forced EOS, runs the decoder on the last step.
    const auto unforced = trtmc::plbart::greedy_generate(
        0, 2, std::nullopt, 1, 5,
        [&](const std::vector<std::int32_t>&) -> trtmc::Span<const float> {
            return {step0.data(), step0.size()};
        });
    check((unforced == std::vector<std::int32_t>{3}), "unforced single step failed");

    // Zero max_new_tokens returns empty without invoking forward.
    check(trtmc::plbart::greedy_generate(
              0, 2, 2, 0, 5,
              [](const std::vector<std::int32_t>&) -> trtmc::Span<const float> {
                  throw std::runtime_error("should not run");
              })
              .empty(),
          "zero max_new_tokens failed");

    // Non-finite logits are rejected.
    std::vector<float> nan_logits = {0.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
    expect_throws(
        [&] {
            (void)trtmc::plbart::greedy_generate(
                0, 2, std::nullopt, 2, 3,
                [&](const std::vector<std::int32_t>&) -> trtmc::Span<const float> {
                    return {nan_logits.data(), nan_logits.size()};
                });
        },
        "non-finite logits must fail");
}

} // namespace

int main() {
    test_runtime_config();
    test_tokenizer();
    test_greedy_generate();
    std::cout << "plbart runtime unit tests passed\n";
    return 0;
}
