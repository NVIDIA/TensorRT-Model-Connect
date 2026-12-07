/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/qwen4_moe_fp8/runtime/lexical_table.h"
#include "families/qwen4_moe_fp8/runtime/native_visual.h"
#include "families/qwen4_moe_fp8/runtime/sampler.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
using nlohmann::json;
using trtmc::qwen4_moe_fp8::LexicalTable;

template <typename Error, typename Action>
void rejected(Action action, const char* message) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void write_bundle(const std::filesystem::path& path) {
    const auto metadata = json{{"table_rows", 3}}.dump();
    const auto header =
        json{
            {"format", 1},
            {"family", "qwen4_moe_fp8"},
            {"task", "text_generation"},
            {"backend", "trt"},
            {"sections",
             {
                 {"ngram_layout.json", {{"offset", 0}, {"length", metadata.size()}}},
                 {"ngram_e4m3.bin", {{"offset", metadata.size()}, {"length", 384}}},
             }},
        }
            .dump();
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    constexpr std::array<char, 8> magic{'B', 'U', 'N', 'D', 'L', 'E', 1, 0};
    out.write(magic.data(), magic.size());
    const auto size = static_cast<std::uint64_t>(header.size());
    for (unsigned i = 0; i < 8; ++i)
        out.put(static_cast<char>((size >> (i * 8)) & 0xffU));
    out << header << metadata << std::string(128, char{0x17}) << std::string(128, char{0x31})
        << std::string(128, char{0x7f});
}

void check_lexical_table() {
    const std::filesystem::path path{"qwen4_fp8_lexical_test.bundle"};
    write_bundle(path);
    {
        const trtmc::BundleReader bundle(path.string());
        LexicalTable table(bundle);
        const auto rows = table.rows(std::vector<std::int64_t>(16, 1));
        if (rows != std::vector<std::uint8_t>(16 * 128, 0x31))
            throw std::runtime_error("Expected rows from the bundle's relative section offset");
        rejected<std::runtime_error>([&] { (void)table.rows(std::vector<std::int64_t>(16, 2)); },
                                     "Expected nonfinite packed rows to be rejected");
    }
    std::filesystem::remove(path);
}
} // namespace

int main() {
    trtmc::qwen4_moe_fp8::NativeVisionConfig vision;
    vision.hidden = 2048;
    vision.max_tokens = 1;
    vision.validate();
    vision.stddev[0] = std::numeric_limits<float>::denorm_min();
    rejected<std::invalid_argument>([&] { vision.validate(); },
                                    "Expected unsafe normalization rejection");

    trtmc::Qwen4Fp8SamplingParams params;
    params.temperature = 1.0F;
    params.top_k = 1;
    params.top_p = 0.9F;
    params.seed = 11097318;
    const auto nucleus = trtmc::create_qwen4_fp8_sampler(params);
    constexpr float logits[]{0.0F, -0.01F};
    const auto sampled = nucleus->sample(logits, 2, params);
    if (sampled.token_id != 1 || sampled.logprob >= 0.0F)
        throw std::runtime_error("Top-p with default top-k must sample the full vocabulary");

    params.top_p = 1.0F;
    const auto greedy = trtmc::create_qwen4_fp8_sampler(params);
    constexpr float separated_logits[]{10.0F, 9.0F};
    if (greedy->sample(separated_logits, 2, params).logprob != 0.0F)
        throw std::runtime_error("A one-token distribution must have zero log probability");

    // This seed's first 32-bit draw is 0xffffffcf, which rounds to one in the old FP32 conversion.
    params.top_k = 3;
    const auto stochastic = trtmc::create_qwen4_fp8_sampler(params);
    constexpr float underflow_logits[]{0.0F, -2.0F, -1000.0F};
    if (stochastic->sample(underflow_logits, 3, params).token_id != 1)
        throw std::runtime_error(
            "An exhausted stochastic draw must fall back to the last positive token");

    stochastic->reset();
    params.top_k = 2;
    constexpr float positive_tail_logits[]{0.0F, -20.0F};
    if (stochastic->sample(positive_tail_logits, 2, params).token_id != 0)
        throw std::runtime_error("The random draw must stay strictly below one");

    check_lexical_table();
}
