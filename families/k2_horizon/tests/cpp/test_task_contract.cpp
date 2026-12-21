/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/k2_horizon/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace trtmc;
void check(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}
class Tokens final : public ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& s) const override {
        if (s.size() > 256 * 1024)
            throw std::runtime_error("oversized prefix reached tokenization");
        return s.empty() ? std::vector<int32_t>{} : std::vector<int32_t>{1, 2, 3};
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string s;
        for (auto id : ids)
            s += std::to_string(id);
        return s;
    }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};
class State final : public K2HorizonInferenceState {
  public:
    int resets{}, rows{};
    void reset() override {
        ++resets;
        rows = 0;
    }
    void bind_to(ITrtModule&) override {}
    void prepare_step(TensorMap& inputs, int32_t n) override {
        check(n > 0 && rows + n <= max_length(), "KV write out of range");
        inputs["cache_start"] = {&rows, {1}, DType::kInt32};
    }
    void advance(int32_t n) override { rows += n; }
    int32_t position() const override { return rows; }
    int32_t max_length() const override { return 256; }
    std::size_t device_memory_bytes() const override { return 0; }
    bool ok() const override { return true; }
};
class Module final : public ITrtModule {
  public:
    std::vector<int> starts;
    std::vector<std::vector<int32_t>> calls;
    bool bad_dtype{};
    TensorMap forward(const TensorMap& inputs) override {
        const auto& tokens = inputs.at("token_id");
        const auto* ids = static_cast<const int32_t*>(tokens.data);
        calls.emplace_back(ids, ids + tokens.shape.at(0));
        starts.push_back(*static_cast<const int32_t*>(inputs.at("cache_start").data));
        logits.fill(0);
        logits[(calls.back().back() + 1) % 8] = 1;
        return {{"logits", {logits.data(), {1, 8}, bad_dtype ? DType::kFloat16 : DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {2};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::array<float, 8> logits{};
};

template <class Error, class F>
void rejects(F f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("K2-Horizon accepted an invalid request");
}
void verify(bool dual) {
    auto single = std::make_unique<Module>();
    auto* decode = single.get();
    auto chunk = dual ? std::make_unique<Module>() : nullptr;
    auto* prefill = chunk.get();
    auto cache = std::make_unique<State>();
    auto* state = cache.get();
    K2HorizonTextGenConfig cfg;
    cfg.vocab_size = 8;
    cfg.eos_token_ids = {0, 5};
    K2HorizonTextGenerationPipeline model(std::move(single), std::move(cache), std::move(cfg),
                                          std::make_shared<Tokens>(), std::move(chunk));
    const auto bindings = model.task_bindings();
    check(bindings.size() == 1 && bindings[0].key.id == internal::ITextContinuation::kTask,
          "missing semantic binding");
    auto& task = *static_cast<internal::ITextContinuation*>(bindings[0].implementation);
    const int32_t tokens[] = {1, 2, 3};
    const internal::ConfigEntry greedy[] = {{"temperature", 0.0},
                                            {"top_k", std::int64_t{-1}},
                                            {"top_p", 0.75},
                                            {"generation_mode", std::string_view{"AR"}}};
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, greedy);
        throw std::runtime_error("oversized raw prefix was accepted");
    } catch (const std::invalid_argument&) {
    }
    const auto answer = task.run({std::string_view{"prompt"}}, greedy);
    check(answer.token_ids == std::vector<int32_t>({4, 5}) && answer.text == "45",
          "native greedy suffix or secondary EOS");
    if (dual) {
        check(prefill->calls == std::vector<std::vector<int32_t>>{{1, 2}, {3}} &&
                  prefill->starts == std::vector<int>{0, 2},
              "wrong shared-cache chunked prefill");
        check(decode->calls == std::vector<std::vector<int32_t>>{{4}} &&
                  decode->starts == std::vector<int>{3},
              "wrong decode position after prefill");
    } else
        check(decode->starts == std::vector<int>({0, 1, 2, 3}), "wrong single-token prefill");
    check(task.run({Span<const int32_t>{tokens}}, {}).token_ids == answer.token_ids,
          "direct IDs changed suffix");
    const internal::ConfigEntry stop{"eos_token_id", int64_t{4}};
    check(task.run({Span<const int32_t>{tokens}}, {&stop, 1}).token_ids == std::vector<int32_t>{4},
          "EOS override");
    check(model.generate_ids({1, 2, 3}, {}).token_ids == std::vector<int32_t>({1, 2, 3, 4, 5}),
          "legacy prefix and suffix");
    const int before = state->resets;
    const internal::ConfigEntry zero{"max_new_tokens", int64_t{0}};
    const auto empty = task.run({Span<const int32_t>{}}, {&zero, 1});
    check(empty.token_ids.empty() && empty.text.empty() && empty.setup_ms == 0 &&
              empty.prefill_ms == 0 && empty.decode_ms == 0,
          "zero budget");
    const int32_t bad = -1;
    alignas(int32_t) unsigned char storage[8]{};
    for (const auto invalid : {Span<const int32_t>{nullptr, 1},
                               {reinterpret_cast<const int32_t*>(storage + 1), 1},
                               {&bad, 1},
                               {}}) {
        rejects<std::invalid_argument>([&] { (void)task.run({invalid}, {}); });
    }
    rejects<internal::ConfigError>([&] { (void)task.run({Span<const int32_t>{tokens, 257}}, {}); });
    for (const internal::ConfigEntry invalid :
         {internal::ConfigEntry{"max_new_tokens", int64_t{-1}},
          {"max_new_tokens", int64_t{INT32_MAX} + 1},
          {"eos_token_id", int64_t{8}},
          {"top_k", int64_t{2}},
          {"repetition_penalty", 1.1},
          {"use_chat_template", true},
          {"stop_on_boxed_answer", true}}) {
        rejects<internal::ConfigError>(
            [&] { (void)task.run({Span<const int32_t>{tokens}}, {&invalid, 1}); });
    }
    check(state->resets == before, "invalid inputs or zero budget executed an engine");
    (dual ? prefill : decode)->bad_dtype = true;
    rejects<std::runtime_error>([&] { (void)task.run({Span<const int32_t>{tokens}}, {}); });
    (dual ? prefill : decode)->bad_dtype = false;
    check(task.run({Span<const int32_t>{tokens}}, {}).token_ids == answer.token_ids,
          "valid recovery");
}
} // namespace

int main() {
    try {
        verify(false);
        verify(true);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
