/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tokenizer_fixture.h"

#include "families/falcon_mamba/runtime/tokenizer.h"
#include "trtmc/bundle.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

TokenizerFixture read_tokenizer_fixture(const char* path, const std::vector<std::string>& prompts) {
    const trtmc::BundleReader bundle(path);
    const auto data = bundle.read_section("tokenizer.json");
    auto tokenizer = trtmc::falcon_mamba::CreateBpeTokenizer(data.data(), data.size(), true);
    TokenizerFixture fixture;
    for (const auto& prompt : prompts)
        fixture.prefixes.push_back(tokenizer->encode(prompt));
    const auto metadata = bundle.read_section("runtime.json");
    const auto capacity = nlohmann::json::parse(metadata.begin(), metadata.end())
                              .at("max_sequence_length")
                              .get<std::int32_t>();
    for (int i = 0; i < capacity / 2; ++i)
        fixture.overflow_prompt += " test";
    const auto length = tokenizer->encode(fixture.overflow_prompt).size();
    if (length < 2 || length >= static_cast<std::size_t>(capacity))
        throw std::runtime_error("Falcon-Mamba capacity probe has an invalid prefix");
    fixture.overflow_budget = capacity - static_cast<std::int64_t>(length) + 1;
    return fixture;
}
