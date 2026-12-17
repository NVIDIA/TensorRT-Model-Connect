/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mochi/runtime/pipeline.h"
#include "families/mochi/runtime/scheduler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace trtmc::mochi;

std::string tokenizer_json(const char* added) {
    return std::string(R"({
        "normalizer": null,
        "pre_tokenizer": {"type":"Sequence","pretokenizers":[{"type":"WhitespaceSplit"},
            {"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}]},
        "post_processor": {"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},
            {"SpecialToken":{"id":"</s>","type_id":0}}],
            "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}},
        "model":{"type":"Unigram","unk_id":2,"vocab":[["<pad>",0],["</s>",0],["<unk>",0],["a",0]]},
        "added_tokens":[{"id":4,"content":")") +
           added + R"("}]})";
}

T5Tokenizer tokenizer(const char* added) {
    const auto data = tokenizer_json(added);
    return T5Tokenizer(data.data(), data.size(), 8);
}

bool rejects_token_alias() {
    if (tokenizer("new").encode("new") != std::vector<std::int32_t>{4, 1})
        return false;
    try {
        (void)tokenizer("a");
        return false;
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find("already exists in the vocabulary") !=
               std::string_view::npos;
    }
}

bool validates_prompt_size_before_loading(bool negative, bool oversized) {
    bool loaded = false;
    Pipeline pipeline(
        [&](const std::string&) -> std::unique_ptr<trtmc::ITrtModule> {
            loaded = true;
            throw std::runtime_error("engine requested");
        },
        tokenizer("new"), {64, 64, 1});
    const std::string prompt(1024 * 1024 + (oversized ? 1 : 0), ' ');
    const trtmc::internal::TextToVideoRequest request{
        negative ? std::string_view("a") : std::string_view(prompt), {}};
    const trtmc::internal::ConfigEntry entry{"negative_prompt", std::string_view(prompt)};
    try {
        (void)pipeline.run(request, negative ? trtmc::internal::ConfigView(&entry, 1)
                                             : trtmc::internal::ConfigView{});
    } catch (const std::invalid_argument& error) {
        return oversized && !loaded &&
               std::string_view(error.what()).find("exceeds the 1 MiB byte limit") !=
                   std::string_view::npos;
    } catch (const std::runtime_error& error) {
        return !oversized && loaded && std::string_view(error.what()) == "engine requested";
    }
    return false;
}
} // namespace

int main() {
    using namespace trtmc::mochi;
    if (!rejects_token_alias() || !validates_prompt_size_before_loading(false, true) ||
        !validates_prompt_size_before_loading(true, true) ||
        !validates_prompt_size_before_loading(false, false)) {
        std::cerr << "Mochi tokenizer or prompt validation failed\n";
        return 1;
    }
    const auto sigma = flow_sigmas(4);
    constexpr std::array<float, 3> interior{0.0125F, 0.025F, 0.275F};
    if (sigma.size() != 5 || sigma.front() != 0.0F || sigma.back() != 1.0F ||
        !std::equal(
            interior.begin(), interior.end(), sigma.begin() + 1,
            [](float expected, float actual) { return std::abs(actual - expected) <= 1e-7F; })) {
        std::cerr << "unexpected Mochi flow schedule\n";
        return 1;
    }
    if (bf16_round(1.00390625F) != 1.0F || bf16_round(1.01171875F) != 1.015625F) {
        std::cerr << "BF16 half-way values must round to even\n";
        return 1;
    }
    // The negative control rounds the guidance product before adding to the base (7.6 -> 7.59375).
    // The FP32 path crosses a rounding midpoint that per-operation BF16 arithmetic loses.
    constexpr float conditional = -5.0F, unconditional = -6.0F, scale = 7.6F;
    const float guided = guided_prediction(conditional, unconditional, scale);
    if (bf16_round(guided) != 1.6015625F ||
        bf16_round(guided) == bf16_round(unconditional + bf16_round(scale))) {
        std::cerr << "guidance rounded before the Euler step\n";
        return 1;
    }
    try {
        (void)flow_sigmas(1);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
