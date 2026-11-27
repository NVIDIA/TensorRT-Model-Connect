/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoe/runtime/sampler.h"
#include "families/granitemoe/runtime/tokenizer.h"

#include <array>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace trtmc::granitemoe;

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
      "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
      "decoder":{"type":"ByteLevel"},"post_processor":{"type":"ByteLevel"},
      "model":{"type":"BPE","byte_fallback":false,"ignore_merges":false,"fuse_unk":false,
               "unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"",
               "vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]},
      "added_tokens":[]
    })");
    const auto tokenizer = Tokenizer::create(document.dump());
    if (tokenizer->encode("ab", 2) != std::vector<std::int32_t>{2})
        throw std::runtime_error("valid tokenizer did not apply its BPE merge");
    for (const auto* bytes : {"\x85", "\xA0", "\xC0\xAF"}) {
        expect_failure<std::invalid_argument>([&] { tokenizer->encode(bytes, 2); });
    }
    for (const auto* field : {"version", "padding", "truncation"}) {
        auto invalid = document;
        invalid[field] =
            field == std::string("version") ? nlohmann::json("1.1") : nlohmann::json::object();
        expect_failure<std::runtime_error>([&] { Tokenizer::create(invalid.dump()); });
    }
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

} // namespace

int main() {
    try {
        test_tokenizer();
        test_seed_mixing();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
