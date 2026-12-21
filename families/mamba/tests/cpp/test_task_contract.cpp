/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mamba/runtime/pipeline.h"

#include <array>
#include <cstring>
#include <iostream>
#include <limits>

extern "C" cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, std::size_t n,
                                            cudaMemcpyKind kind) {
    if (kind != cudaMemcpyDeviceToHost || !dst || !src)
        return cudaErrorInvalidValue;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}

namespace {
using namespace trtmc;
class State final : public MambaInferenceState {
  public:
    int pos{0};
    int resets{0};
    void reset() override {
        ++resets;
        pos = 0;
    }
    void bind_to(ITrtModule&) override {}
    void prepare_step(TensorMap& inputs, int32_t) override {
        inputs["position"] = {&pos, {1}, DType::kInt32};
    }
    void advance(int32_t count) override { pos += count; }
    int32_t position() const override { return pos; }
    int32_t max_length() const override { return -1; }
    int32_t num_layers() const override { return 1; }
    bool needs_attention_mask() const override { return false; }
    std::size_t device_memory_bytes() const override { return 0; }
    const char* state_type() const override { return "recurrent"; }
    bool ok() const override { return true; }
};

class Tokenizer final : public ITokenizer {
  public:
    mutable std::string last_text;
    std::vector<std::int32_t> encode(const std::string& text) const override {
        last_text = text;
        return text.empty() ? std::vector<std::int32_t>{}
                            : std::vector<std::int32_t>{0, 1, 2, 3, 4};
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string out;
        for (auto id : ids)
            out += static_cast<char>('0' + id);
        return out;
    }
    std::int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

class Engine final : public ITrtModule {
  public:
    std::vector<std::vector<int>> chunks;
    bool invalid_logits{false};
    TensorMap forward(const TensorMap&) override {
        throw std::logic_error("expected asynchronous engine");
    }
    void forward_async(const TensorMap& inputs) override {
        const auto& input = inputs.at("token_id");
        const auto* ids = static_cast<const int*>(input.data);
        chunks.emplace_back(ids, ids + input.shape.at(0));
        const auto pos = *static_cast<const int*>(inputs.at("position").data);
        const int prediction = (ids[input.shape.at(0) - 1] + pos + input.shape.at(0)) % 8;
        logits.fill(0.0F);
        logits[prediction] = 1.0F;
        logits[(prediction + 1) % 8] = 0.8F;
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return {}; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override {
        return {{"logits", {1, 8}, DType::kFloat32, false}};
    }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string& key) const override { return key == "logits"; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override {
        return {1, invalid_logits ? 7 : 8};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {2};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& key) const override {
        return key == "logits" ? const_cast<float*>(logits.data()) : nullptr;
    }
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

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void exercise() {
    auto state = std::make_unique<State>();
    auto* observed = state.get();
    auto prefill = std::make_unique<Engine>();
    auto* pref = prefill.get();
    auto tokenizer = std::make_shared<Tokenizer>();
    RecurrentGenConfig cfg;
    cfg.vocab_size = 8;
    cfg.id_eos = 1;
    cfg.chat_template_format = "chatml";
    RecurrentPipeline model(std::make_unique<Engine>(), std::move(state), cfg, nullptr, "mamba",
                            tokenizer, "", std::move(prefill));
    const auto bindings = model.task_bindings();
    using Task = internal::ITextContinuation;
    check(bindings.size() == 1 && bindings[0].key.id == Task::kTask && bindings[0].key.major == 1 &&
              bindings[0].key.minor == 0,
          "binding");
    auto& task = *static_cast<Task*>(bindings[0].implementation);
    const std::int32_t prefix[] = {0, 1, 2, 3, 4};
    const auto source = Span<const std::int32_t>{prefix};
    const internal::ConfigEntry chat[] = {{"use_chat_template", true},
                                          {"enable_thinking", false},
                                          {"max_new_tokens", std::int64_t{0}}};
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, chat);
        throw std::runtime_error("oversized prefix accepted");
    } catch (const std::invalid_argument&) {
    }
    check(tokenizer->last_text.empty() && observed->resets == 0,
          "oversized prefix reached the model");
    auto base_cfg = cfg;
    base_cfg.chat_template_format.clear();
    auto raw_tokenizer = std::make_shared<Tokenizer>();
    RecurrentPipeline base(std::make_unique<Engine>(), std::make_unique<State>(), base_cfg, nullptr,
                           "mamba", raw_tokenizer, "", std::make_unique<Engine>());
    const auto base_request = base.run({std::string_view{"question"}}, chat);
    check(raw_tokenizer->last_text == "question" &&
              base_request.token_ids == base.run({std::string_view{"question"}}, {}).token_ids,
          "the base checkpoint uses raw text when no template is available");
    auto first = task.run({std::string_view{"question"}}, chat);
    check(first.token_ids == std::vector<int>{1} && first.text == "1", "checkpoint EOS output");
    check(pref->chunks == std::vector<std::vector<int>>{{0, 1}, {2, 3}, {4}} && observed->pos == 5,
          "prefill boundaries");
    check(
        tokenizer->last_text ==
            "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "rendered chat");
    const internal::ConfigEntry override_eos[] = {{"eos_token_id", std::int64_t{7}},
                                                  {"max_new_tokens", std::int64_t{2}}};
    auto second = task.run({source}, override_eos);
    check(second.token_ids == std::vector<int>({1, 7}) && observed->resets == 2,
          "EOS override or state reset");
    const internal::ConfigEntry sample[] = {{"temperature", 1.0},
                                            {"top_k", std::int64_t{2}},
                                            {"top_p", 1.0},
                                            {"min_p", 0.05},
                                            {"seed", std::int64_t{7}},
                                            {"max_new_tokens", std::int64_t{6}},
                                            {"eos_token_id", std::int64_t{6}}};
    auto seeded = task.run({source}, sample);
    check(!seeded.token_ids.empty() && task.run({source}, sample).token_ids == seeded.token_ids,
          "reproducible sample");
    internal::ConfigEntry full_vocab[] = {{"seed", std::int64_t{7}},
                                          {"temperature", 0.9},
                                          {"top_p", 0.9},
                                          {"top_k", std::int64_t{0}},
                                          {"max_new_tokens", std::int64_t{8}},
                                          {"eos_token_id", std::int64_t{7}}};
    const auto unrestricted = task.run({source}, full_vocab);
    full_vocab[3].value = std::int64_t{-5};
    check(unrestricted.token_ids.size() > 1 &&
              task.run({source}, full_vocab).token_ids == unrestricted.token_ids,
          "negative top-k must use the same seeded full-vocabulary sampler as zero");
    const internal::ConfigEntry checkpoint_eos{"eos_token_id", std::int64_t{INT32_MIN}};
    check(task.run({source}, {&checkpoint_eos, 1}).token_ids == first.token_ids,
          "negative override must select the checkpoint EOS");
    const auto before = observed->resets;
    alignas(std::int32_t) unsigned char unaligned[sizeof(std::int32_t) + 1]{};
    const std::int32_t invalid = 8;
    for (auto ids : {Span<const std::int32_t>{&invalid, 1},
                     {reinterpret_cast<const std::int32_t*>(unaligned + 1), 1},
                     {nullptr, 1},
                     {prefix, static_cast<std::size_t>(INT32_MAX)}}) {
        try {
            (void)task.run({ids}, {});
            throw std::runtime_error("invalid prefix accepted");
        } catch (const std::invalid_argument&) {
        }
    }
    for (internal::ConfigEntry invalid :
         {internal::ConfigEntry{"max_new_tokens", std::int64_t{INT64_MAX}},
          {"eos_token_id", std::int64_t{8}},
          {"top_p", 1.000000001},
          {"temperature", 1e-100},
          {"repetition_penalty", 1.1},
          {"use_chat_template", true}}) {
        try {
            (void)task.run({source}, {&invalid, 1});
            throw std::runtime_error("invalid configuration accepted");
        } catch (const internal::ConfigError&) {
        }
    }
    check(observed->resets == before && task.run({source}, {}).token_ids == first.token_ids,
          "invalid requests altered recurrent state");
    pref->invalid_logits = true;
    bool rejected_shape = false;
    try {
        (void)task.run({source}, {});
    } catch (const std::runtime_error&) {
        rejected_shape = true;
    }
    pref->invalid_logits = false;
    check(rejected_shape && task.run({source}, {}).token_ids == first.token_ids,
          "invalid logits shape or recovery");
    check(task.run({Span<const std::int32_t>{}}, {}).token_ids.empty(),
          "empty input must not emit tokens");
}
} // namespace

int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
