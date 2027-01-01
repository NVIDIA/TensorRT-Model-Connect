/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cpmant/runtime/runtime_config.h"

#include <stdexcept>
#include <string>

namespace {

template <class Parse>
void reject_raw_nul(const std::string& contents, const std::string& section, Parse parse) {
    parse(contents);
    const auto malformed = contents + '\0' + " ";
    try {
        parse(malformed);
    } catch (const std::runtime_error& error) {
        if (error.what() == "CPM-Ant " + section + " contains a raw NUL byte")
            return;
        throw;
    }
    throw std::runtime_error("JSON parser accepted a raw NUL");
}

} // namespace

int main() {
    using namespace trtmc::cpmant;
    const std::string config = R"({
        "vocab_size": 3, "num_hidden_layers": 1, "num_attention_heads": 1,
        "head_dim": 4, "max_cache_length": 8, "precision": "fp32",
        "prompt_length": 2, "bos_token_id": 1, "eos_token_id": 2
    })";
    reject_raw_nul(config, "runtime.json", parse_runtime_config);
    const auto parsed = parse_runtime_config(config);
    if (parsed.cache_precision != CachePrecision::kFloat32)
        throw std::runtime_error("fp32 runtime.json did not select a float32 cache");
    auto half = config;
    half.replace(half.find("\"fp32\""), 6, "\"fp16\"");
    if (parse_runtime_config(half).cache_precision != CachePrecision::kFloat16)
        throw std::runtime_error("fp16 runtime.json did not select a float16 cache");
    auto other = config;
    other.replace(other.find("\"fp32\""), 6, "\"bf16\"");
    try {
        parse_runtime_config(other);
        throw std::logic_error("bf16 runtime.json was accepted");
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != "CPM-Ant runtime.json precision must be fp16 or fp32")
            throw;
    }
    reject_raw_nul(R"(["<pad>", "<s>", "</s>"])", "vocabulary.json",
                   [&](const auto& text) { return parse_vocabulary(text, parsed); });
}
