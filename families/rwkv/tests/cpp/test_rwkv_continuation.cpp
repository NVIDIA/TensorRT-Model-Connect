/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rwkv/runtime/continuation.h"
#include "families/rwkv/runtime/sampler.h"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace trtmc;
using namespace trtmc::internal;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Error, class Function>
void rejects(Function call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("invalid request accepted");
}

struct Tokenizer final : ITokenizer {
    mutable std::string prompt;
    std::vector<int32_t> encode(const std::string& text) const override {
        prompt = text;
        return {1, 1, 3};
    }
    std::string decode(const std::vector<int32_t>&) const override { return {}; }
    int32_t id_for_token(std::string_view) const override { return 0; }
    std::string token_for_id(int32_t) const override { return {}; }
};

void check_config() {
    const auto defaults = rwkv::continuation_config({}, 8);
    check(defaults.max_new_tokens == 128 && defaults.top_k == 1 && defaults.temperature == 1 &&
              defaults.top_p == 1 && defaults.min_p == 0 && defaults.seed == -1 &&
              !defaults.use_chat_template && defaults.enable_thinking &&
              rwkv_sampling_params_from_config(defaults, 2).eos_token_id == 2,
          "defaults");
    const ConfigEntry options[] = {{"max_new_tokens", int64_t{0}},
                                   {"temperature", 0.5},
                                   {"top_k", int64_t{3}},
                                   {"top_p", 0.75},
                                   {"min_p", 0.125},
                                   {"seed", int64_t{17}},
                                   {"eos_token_id", int64_t{0}},
                                   {"use_chat_template", true},
                                   {"enable_thinking", false}};
    const auto cfg = rwkv::continuation_config(options, 8);
    const auto params = rwkv_sampling_params_from_config(cfg, 2);
    check(cfg.max_new_tokens == 0 && cfg.use_chat_template && !cfg.enable_thinking &&
              params.temperature == 0.5 && params.top_k == 3 && params.top_p == 0.75 &&
              params.min_p == 0.125 && params.seed == 17 && params.eos_token_id == 0,
          "overrides");
    const ConfigEntry invalid[] = {{"unknown", true},
                                   {"max_new_tokens", false},
                                   {"max_new_tokens", int64_t{-1}},
                                   {"top_k", int64_t{-1}},
                                   {"stop_check_interval", int64_t{0}},
                                   {"stop_check_interval", int64_t{1} << 32},
                                   {"stop_on_boxed_answer", int64_t{1}},
                                   {"system_prompt", false},
                                   {"repetition_penalty", 0.0},
                                   {"generation_mode", std::string_view{"diffusion"}},
                                   {"temperature", -1.0},
                                   {"top_p", 1.0000000001},
                                   {"min_p", -0.1},
                                   {"temperature", std::numeric_limits<double>::quiet_NaN()},
                                   {"temperature", std::numeric_limits<double>::infinity()},
                                   {"seed", int64_t{1} << 32},
                                   {"eos_token_id", int64_t{8}}};
    for (const auto& entry : invalid)
        rejects<ConfigError>([&] { rwkv::continuation_config({&entry, 1}, 8); });
    const ConfigEntry repeated[] = {options[0], options[0]};
    rejects<ConfigError>([&] { rwkv::continuation_config(repeated, 8); });
}

void check_prefix() {
    const RecurrentGenConfig model{8, 1, 2, false, "chatml"};
    Tokenizer tokenizer;
    auto cfg = rwkv::continuation_config({}, model.vocab_size);
    auto prefix = [&](TextSource source) {
        return rwkv::prefix_ids({source}, cfg, model, tokenizer);
    };
    int32_t ids[] = {1, 1, 7};
    const Span<const int32_t> tokens{ids};
    const auto copy = prefix(tokens);
    ids[2] = 0;
    check(copy == std::vector<int32_t>({1, 1, 7}) && tokenizer.prompt.empty(), "borrowed tokens");
    check(prefix(std::string_view{"abc"}) == std::vector<int32_t>({1, 1, 3}), "plain text");
    rejects<std::invalid_argument>([&] { prefix(Span<const int32_t>{}); });
    rejects<std::invalid_argument>([&] { prefix(Span<const int32_t>{nullptr, 1}); });
    rejects<std::invalid_argument>(
        [&] { prefix(Span<const int32_t>{ids, static_cast<std::size_t>(INT32_MAX)}); });
    for (int32_t invalid : {-1, 8}) {
        ids[2] = invalid;
        rejects<std::invalid_argument>([&] { prefix(tokens); });
    }
    ids[2] = 7;
    const ConfigEntry chat[] = {{"use_chat_template", true},
                                {"system_prompt", std::string_view{"Be concise."}},
                                {"enable_thinking", false}};
    cfg = rwkv::continuation_config(chat, model.vocab_size);
    check(prefix(std::string_view{"abc"}) == std::vector<int32_t>({1, 3}) &&
              tokenizer.prompt == "<|im_start|>user\nabc<|im_end|>\n<|im_start|>assistant\n"
                                  "<think>\n\n</think>\n\n",
          "chat uses only the user prefix and deduplicates BOS");
    rejects<ConfigError>([&] { prefix(tokens); });
}

void check_application_options() {
    const ConfigEntry options[] = {{"stop_on_boxed_answer", true},
                                   {"stop_check_interval", int64_t{4}},
                                   {"repetition_penalty", 1.25},
                                   {"generation_mode", std::string_view{"autoregressive"}}};
    const auto cfg = rwkv::continuation_config(options, 8);
    const auto params = rwkv_sampling_params_from_config(cfg, 2);
    check(cfg.max_new_tokens == 128 && params.eos_token_id == 2 && params.top_k == 1,
          "dataset and CLI controls preserve RWKV decoding defaults");
}
} // namespace

int main() try {
    check_config();
    check_prefix();
    check_application_options();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
