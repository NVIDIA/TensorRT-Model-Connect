/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/jamba/runtime/pipeline.h"
#include "test_decoder.h"

#include <stdexcept>

namespace {
class Tokens final : public trtmc::jamba::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& text) const override {
        ++calls;
        return text.empty() ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{1, 4};
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string text;
        for (auto id : ids)
            text += std::to_string(id);
        return text;
    }
    mutable int calls{0};
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

void check(bool pass) {
    if (!pass)
        throw std::runtime_error("Jamba continuation contract failed");
}
} // namespace

int main() {
    using namespace trtmc;
    using namespace trtmc::internal;
    auto engine = std::make_unique<jamba::test::Decoder>();
    auto tokenizer = std::make_unique<Tokens>();
    auto* counted = tokenizer.get();
    auto* observed = engine.get();
    jamba::Pipeline model(
        std::move(engine), std::move(tokenizer),
        {8,
         24,
         1,
         6,
         {{"past_k_0", "present_k_0", {24, 1}}, {"past_ssm_0", "present_ssm_0", {2, 1}}}});
    const auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == "text_continuation" &&
          bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
          bindings[0].implementation == static_cast<ITextContinuation*>(&model));
    auto& task = *static_cast<ITextContinuation*>(bindings[0].implementation);
    const TextContinuationRequest prompt{std::string_view("prompt")};
    const auto result = task.run(prompt, {});
    check(result.token_ids == std::vector<std::int32_t>{5, 6} && result.text == "56" &&
          observed->steps == 3);
    const std::int32_t raw_ids[] = {1, 4};
    const ConfigEntry limit[] = {{"max_new_tokens", std::int64_t{1}}};
    check(task.run({Span<const std::int32_t>{raw_ids}}, limit).text == "5");
    const ConfigEntry eos[] = {{"eos_token_id", std::int64_t{2}}};
    check(task.run({std::string_view{}}, eos).text == "2");
    observed->repeat = true;
    const auto default_length = task.run(prompt, {}).token_ids;
    check(default_length == std::vector<std::int32_t>(16, 4));
    const ConfigEntry default_sentinel[] = {{"max_new_tokens", std::int64_t{0}}};
    check(task.run(prompt, default_sentinel).token_ids == default_length);
    observed->repeat = false;
    const ConfigEntry completion_profile[] = {{"temperature", 0.0},
                                              {"top_k", std::int64_t{1}},
                                              {"seed", std::int64_t{0}},
                                              {"use_chat_template", false}};
    const auto deterministic = task.run(prompt, completion_profile);
    check(deterministic.token_ids == result.token_ids && deterministic.text == result.text);
    const ConfigEntry seeded[] = {{"seed", std::int64_t{42}}};
    const auto another_seed = task.run(prompt, seeded);
    check(another_seed.token_ids == result.token_ids && another_seed.text == result.text);
    const auto steps = observed->steps;
    const auto calls = counted->calls;
    try {
        const ConfigEntry invalid[] = {{"top_k", std::int64_t{2}}};
        (void)task.run(prompt, invalid);
        return 1;
    } catch (const ConfigError&) {
    }
    try {
        const ConfigEntry invalid[] = {{"temperature", 0.5}};
        (void)task.run(prompt, invalid);
        return 1;
    } catch (const ConfigError&) {
    }
    try {
        const ConfigEntry seed[] = {{"seed", std::int64_t{1} << 32}};
        (void)task.run(prompt, seed);
        return 1;
    } catch (const ConfigError&) {
    }
    try {
        const std::int32_t invalid_ids[] = {8};
        (void)task.run({Span<const std::int32_t>{invalid_ids}}, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    try {
        const ConfigEntry invalid[] = {{"max_new_tokens", std::int64_t{24}}};
        (void)task.run(prompt, invalid);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    if (counted->calls != calls)
        throw std::runtime_error("Jamba tokenized a prefix with no remaining input slots");
    const std::string oversized(256 * 1024 + 1, ' ');
    try {
        (void)task.run({std::string_view{oversized}}, {});
        throw std::runtime_error("Jamba accepted an oversized raw prefix");
    } catch (const std::invalid_argument&) {
    }
    check(counted->calls == calls);
    const ConfigEntry only_one_slot[] = {{"max_new_tokens", std::int64_t{23}}};
    try {
        (void)task.run({Span<const std::int32_t>{raw_ids}}, only_one_slot);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    try {
        (void)task.run(prompt, only_one_slot);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    check(counted->calls == calls + 1);
    check(observed->steps == steps && task.run(prompt, {}).token_ids == result.token_ids);
}
