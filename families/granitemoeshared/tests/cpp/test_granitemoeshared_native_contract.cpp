/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoeshared/runtime/sampler.h"
#include "families/granitemoeshared/runtime/stream_work.h"
#include "families/granitemoeshared/runtime/tokenizer.h"

#include <array>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::granitemoeshared;

template <typename Exception, typename Action>
void expect_failure(Action action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("unsupported request was accepted");
}

void test_tokenizer() {
    auto document = nlohmann::json::parse(R"({
      "version":"1.0","truncation":null,"padding":null,"normalizer":null,
      "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}]},
      "decoder":{"type":"ByteLevel"},"post_processor":null,
      "model":{"type":"BPE","byte_fallback":false,"ignore_merges":false,"fuse_unk":false,
               "unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,
               "vocab":{"a":0,"b":1,"ab":2,"1":3,"2":4,"12":5},"merges":[["a","b"],["1","2"]]},
      "added_tokens":[]
    })");
    const auto tokenizer = Tokenizer::create(document.dump());
    if (tokenizer->encode("ab", 2) != std::vector<std::int32_t>{2})
        throw std::runtime_error("valid tokenizer did not apply its BPE merge");
    if (tokenizer->encode("12", 2) != std::vector<std::int32_t>{3, 4})
        throw std::runtime_error("numeric characters were merged across Digits boundaries");
    if (tokenizer->decode({0, 50000, 1}) != "ab")
        throw std::runtime_error("an embedding-only ID changed the decoded continuation");
    try {
        tokenizer->encode(std::string(100000, 'a'), 2);
        throw std::logic_error("oversized BPE word was accepted");
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("BPE piece cannot fit") == std::string_view::npos)
            throw std::runtime_error("oversized word was rejected too late during BPE");
    }
    auto nul = document.dump();
    nul.append(1, '\0');
    nul += "{}";
    expect_failure<std::runtime_error>([&] { Tokenizer::create(nul); });
    for (const auto* bytes : {"\x85", "\xA0", "\xC0\xAF"}) {
        expect_failure<std::invalid_argument>([&] { tokenizer->encode(bytes, 2); });
    }
    for (const auto* field : {"version", "padding", "truncation"}) {
        auto invalid = document;
        invalid[field] =
            field == std::string("version") ? nlohmann::json("1.1") : nlohmann::json::object();
        expect_failure<std::runtime_error>([&] { Tokenizer::create(invalid.dump()); });
    }
    document["model"]["vocab"] = {{"a", 0}, {"©", 1}};
    document["model"]["merges"] = nlohmann::json::array();
    document["added_tokens"].push_back({{"id", 2},
                                        {"content", "Ã"},
                                        {"lstrip", false},
                                        {"rstrip", false},
                                        {"single_word", false},
                                        {"normalized", false},
                                        {"special", false}});
    const auto with_added = Tokenizer::create(document.dump());
    if (with_added->encode("Ã", 2) != std::vector<std::int32_t>{2})
        throw std::runtime_error("literal added token did not match");
    if (with_added->encode("é", 2) != std::vector<std::int32_t>{1})
        throw std::runtime_error("added token changed the base ByteLevel vocabulary");
}

void test_stream_recovery() {
    require_live_profiles(true, true);
    expect_failure<std::runtime_error>([] { require_live_profiles(true, false); });
    expect_failure<std::runtime_error>([] { require_live_profiles(false, true); });
    int drains = 0;
    const auto drain = [&] { ++drains; };
    if (drain_on_error([] { return 42; }, drain) != 42 || drains != 0)
        throw std::runtime_error("a successful request drained the shared stream");
    expect_failure<std::invalid_argument>(
        [&] { drain_on_error([] { throw std::invalid_argument("enqueue failed"); }, drain); });
    if (drains != 1)
        throw std::runtime_error("a failed request did not drain the shared stream");
}

void test_seed_mixing() {
    constexpr std::array<float, 4> logits{0.0F, -0.0001F, -0.0002F, -0.0003F};
    SamplingParams params;
    params.top_k = 4;
    std::vector<std::int32_t> first;
    for (int seed : {1, 2, 3, 4}) {
        params.seed = seed;
        auto sampler = create_sampler(params);
        auto repeat = create_sampler(params);
        const auto sample = sampler->sample(logits.data(), logits.size(), params).token_id;
        if (sample != repeat->sample(logits.data(), logits.size(), params).token_id)
            throw std::runtime_error("sampling seed is not reproducible");
        first.push_back(sample);
    }
    if (first != std::vector<std::int32_t>{3, 1, 1, 3})
        throw std::runtime_error("the first seeded draws do not match the SplitMix64 sequence");
}

void test_unlimited_top_k() {
    constexpr std::array<float, 4> logits{0.0F, -0.1F, -0.2F, -0.3F};
    SamplingParams unlimited;
    unlimited.top_k = 0;
    auto capped = unlimited;
    capped.top_k = static_cast<std::int32_t>(logits.size());
    auto unrestricted_sampler = create_sampler(unlimited);
    auto capped_sampler = create_sampler(capped);
    for (int i = 0; i < 16; ++i) {
        const auto unrestricted =
            unrestricted_sampler->sample(logits.data(), logits.size(), unlimited).token_id;
        const auto all_tokens =
            capped_sampler->sample(logits.data(), logits.size(), capped).token_id;
        if (unrestricted != all_tokens)
            throw std::runtime_error("top_k=0 did not sample across the full vocabulary");
    }
}

} // namespace

int main() {
    try {
        test_tokenizer();
        test_stream_recovery();
        test_seed_mixing();
        test_unlimited_top_k();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
