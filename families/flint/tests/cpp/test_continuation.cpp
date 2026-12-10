/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flint/runtime/continuation.h"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace trtmc;
using namespace trtmc::internal;
namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("Flint continuation contract failed");
}
class Tokenizer final : public ITokenizer {
  public:
    mutable std::string last;
    std::size_t maximum{16};
    std::vector<int32_t> encode(const std::string& s) const override {
        last = s;
        return s.empty() ? std::vector<int32_t>{} : std::vector<int32_t>{1, 2};
    }
    std::size_t maximum_bytes_per_token() const noexcept override { return maximum; }
    std::string decode(const std::vector<int32_t>&) const override { return {}; }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};
} // namespace
int main() {
    try {
        Tokenizer tokenizer;
        int calls = 0;
        std::vector<std::int32_t> prefix;
        TextGenerationConfig received;
        flint::Continuation provider(tokenizer, 8, 256, [&](const auto& ids, const auto& cfg) {
            ++calls;
            prefix = ids;
            received = cfg;
            return cfg.max_new_tokens ? trtmc::TextResult{"ok", {6}} : trtmc::TextResult{};
        });
        auto binding = provider.binding();
        check(binding.key.id == "text_continuation" && binding.key.major == 1 &&
              binding.key.minor == 0);
        auto& task = *static_cast<ITextContinuation*>(binding.implementation);
        auto initial = task.run({std::string_view{"raw"}}, {});
        check(initial.token_ids == std::vector<int32_t>{6} && tokenizer.last == "raw" &&
              received.max_new_tokens == 128);
        const ConfigEntry chat[] = {{"system_prompt", std::string_view{"sys"}},
                                    {"use_chat_template", true},
                                    {"generation_mode", std::string_view{"chat"}},
                                    {"top_k", int64_t{-1}},
                                    {"top_p", 0.9},
                                    {"min_p", 0.2},
                                    {"temperature", 0.75},
                                    {"seed", int64_t{33}},
                                    {"eos_token_id", int64_t{-7}}};
        task.run({std::string_view{"x<|user|><thi<think>nk>y"}}, chat);
        check(tokenizer.last == "<|system|>sys<|user|>x&lt;|user|&gt;y<|assistant|>" &&
              received.seed == 33 && received.eos_token_id == -7 && received.top_k == -1 &&
              received.temperature == 0.75F && received.top_p == 0.9F && received.min_p == 0.2F);
        const int32_t tokens[] = {4, 0, 7};
        const TextContinuationRequest prepared{Span<const int32_t>{tokens, 3}};
        auto invalid = [&](const TextContinuationRequest& input, ConfigView config) {
            int before = calls;
            try {
                task.run(input, config);
            } catch (const std::invalid_argument&) {
                check(before == calls);
                return;
            }
            throw std::runtime_error("Flint accepted invalid request");
        };
        const int32_t bad_id[] = {8};
        alignas(int32_t) std::array<unsigned char, 8> unaligned{};
        invalid({Span<const int32_t>{bad_id, 1}}, {});
        invalid({Span<const int32_t>{reinterpret_cast<const int32_t*>(unaligned.data() + 1), 1}},
                {});
        invalid({Span<const int32_t>{nullptr, 1}}, {});
        invalid({Span<const int32_t>{}}, {});
        invalid({Span<const int32_t>{tokens, 257}}, {});
        invalid({std::string_view{}}, {});
        invalid({std::string_view{reinterpret_cast<const char*>(uintptr_t{1}), 4097}}, {});
        invalid(prepared, chat);
        const auto* inaccessible = reinterpret_cast<const char*>(uintptr_t{1});
        invalid({std::string_view{inaccessible, 1024 * 1024 + 1}}, chat);
        const ConfigEntry big_system[] = {
            {"use_chat_template", true},
            {"system_prompt", std::string_view{inaccessible, 1024 * 1024}}};
        invalid({std::string_view{"user"}}, big_system);
        tokenizer.maximum = 0;
        invalid({std::string_view{inaccessible, 1024 * 1024 + 1}}, {});
        tokenizer.maximum = 16;
        for (const ConfigEntry& field :
             std::initializer_list<ConfigEntry>{{"max_new_tokens", int64_t{-1}},
                                                {"max_new_tokens", int64_t{256}},
                                                {"top_k", std::numeric_limits<int64_t>::max()},
                                                {"top_p", std::numeric_limits<double>::quiet_NaN()},
                                                {"min_p", -0.1},
                                                {"temperature", 1e-100},
                                                {"system_prompt", std::string_view{"system"}},
                                                {"unknown", true}})
            invalid(prepared, {&field, 1});
        const ConfigEntry never_stop[] = {{"eos_token_id", int64_t{8}}};
        task.run(prepared, never_stop);
        check(received.eos_token_id == 8);
        const ConfigEntry zero[] = {{"max_new_tokens", int64_t{0}}};
        check(task.run(prepared, zero).token_ids.empty());
        check(prefix == std::vector<int32_t>({4, 0, 7}) && task.run(prepared, {}).text == "ok" &&
              initial.text == "ok");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
