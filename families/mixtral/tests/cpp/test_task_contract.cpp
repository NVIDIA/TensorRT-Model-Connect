/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/mixtral/runtime/pipeline.h"

#include <array>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace trtmc;
class State final : public MixtralInferenceState {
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
    int32_t max_length() const override { return 5; }
    int32_t num_layers() const override { return 1; }
    bool needs_attention_mask() const override { return false; }
    std::size_t device_memory_bytes() const override { return 0; }
    const char* state_type() const override { return "test"; }
    bool ok() const override { return true; }
};

class Tokenizer final : public ITokenizer {
  public:
    mutable std::string last;
    int answer_format = 0;
    std::vector<int32_t> encode(const std::string& text) const override {
        if (text.size() > 256 * 1024)
            throw std::runtime_error("oversized prefix reached tokenization");
        last = text;
        if (text == "prefix")
            return {1, 2};
        if (text == "<start_of_turn>user\nprefix<end_of_turn>\n<start_of_turn>model\n")
            return {1, 1, 2};
        if (text.empty())
            return {};
        throw std::runtime_error("incorrect templated prefix");
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        if (answer_format && !ids.empty())
            return answer_format == 1 ? "\\boxed{4}" : "Final answer: 4";
        std::string text;
        for (auto id : ids)
            text += static_cast<char>('0' + id);
        return text;
    }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};
class Engine final : public ITrtModule {
  public:
    int calls{};
    bool invalid_shape{};
    std::vector<int> consumed;
    TensorMap forward(const TensorMap& in) override {
        ++calls;
        const auto id = *static_cast<const int32_t*>(in.at("token_id").data);
        const auto pos = *static_cast<const int32_t*>(in.at("position").data);
        consumed.push_back(id);
        const int best = (id + pos + 1) % 8;
        logits.fill(0.0F);
        logits[best] = 1.0F;
        logits[(best + 1) % 8] = 0.8F;
        return {{"logits", {logits.data(), {1, invalid_shape ? 7 : 8}, DType::kFloat32}}};
    }
    void forward_async(const TensorMap&) override {
        throw std::runtime_error("unexpected device call");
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
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string& name) const override { return name == "logits"; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {1, 8}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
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
void check(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
void exercise() {
    auto state = std::make_unique<State>();
    auto* s = state.get();
    auto tokenizer = std::make_shared<Tokenizer>();
    auto module = std::make_unique<Engine>();
    auto* dec = module.get();
    MixtralTextGenConfig cfg;
    cfg.vocab_size = 8;
    cfg.id_bos = 1;
    cfg.id_eos = 7;
    cfg.chat_template_format = "gemma";
    cfg.prefill_max_length = 5;
    MixtralTextGenerationPipeline model(std::move(module), std::move(state), cfg, tokenizer,
                                        nullptr);
    using Task = internal::ITextContinuation;
    const auto binding = model.task_bindings();
    check(binding.size() == 1 && binding[0].key.id == Task::kTask && binding[0].key.major == 1 &&
              binding[0].key.minor == 0,
          "wrong Task");
    auto& task = *static_cast<Task*>(binding[0].implementation);
    const int32_t prefix[] = {1, 2};
    auto ids = Span<const int32_t>{prefix};
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, {});
        throw std::runtime_error("oversized raw prefix was accepted");
    } catch (const std::invalid_argument&) {
    }
    const trtmc::internal::ConfigEntry long_mode{"generation_mode", std::string_view{oversized}};
    try {
        (void)task.run({std::string_view{"prefix"}}, {&long_mode, 1});
        throw std::runtime_error("oversized mode was accepted");
    } catch (const trtmc::internal::ConfigError&) {
    }
    const auto first = task.run({std::string_view{"prefix"}}, {});
    check(first.token_ids == std::vector<int32_t>({4, 7}) && first.text == "47",
          "default continuation");
    const internal::ConfigEntry penalty{"repetition_penalty", 1.25};
    check(task.run({std::string_view{"prefix"}}, {&penalty, 1}).token_ids == first.token_ids,
          "legacy positive repetition penalty preserves native scores");
    auto raw_cfg = cfg;
    raw_cfg.chat_template_format.clear();
    MixtralTextGenerationPipeline raw_model(std::make_unique<Engine>(), std::make_unique<State>(),
                                            raw_cfg, tokenizer, nullptr);
    const internal::ConfigEntry fallback_chat{"use_chat_template", true};
    check(raw_model.run({std::string_view{"prefix"}}, {&fallback_chat, 1}).token_ids ==
                  first.token_ids &&
              tokenizer->last == "prefix",
          "unrecognized chat template must preserve raw input");
    const internal::ConfigEntry chat{"use_chat_template", true};
    dec->consumed.clear();
    check(task.run({std::string_view{"prefix"}}, {&chat, 1}).token_ids == first.token_ids &&
              dec->consumed == std::vector<int>({1, 2, 4}),
          "chat must be rendered exactly once with one BOS");
    const internal::ConfigEntry override_stop{"eos_token_id", std::int64_t{4}};
    check(task.run({ids}, {&override_stop, 1}).token_ids == std::vector<int32_t>{4},
          "EOS replacement");
    const int32_t full[] = {1, 2, 1, 2, 1};
    check(task.run({Span<const int32_t>{full}}, {}).token_ids == std::vector<int32_t>{6} &&
              s->position() == 5,
          "full cache must preserve prompt and stop after its prediction");
    internal::ConfigEntry format[] = {{"stop_on_boxed_answer", true},
                                      {"stop_check_interval", std::int64_t{-1}},
                                      {"max_new_tokens", std::int64_t{0}}};
    for (auto kind : {1, 2}) {
        tokenizer->answer_format = kind;
        check(task.run({ids}, format).token_ids == std::vector<int32_t>{4},
              "answer marker stopping interval");
    }
    tokenizer->answer_format = 0;
    internal::ConfigEntry sample[] = {{"temperature", 0.8},
                                      {"top_p", 0.95},
                                      {"top_k", std::int64_t{0}},
                                      {"min_p", 0.05},
                                      {"seed", std::int64_t{42}}};
    const auto seeded = task.run({ids}, sample);
    sample[2].value = std::int64_t{-3};
    check(!seeded.token_ids.empty() && task.run({ids}, sample).token_ids == seeded.token_ids,
          "seed and unrestricted top-k");
    const int calls = dec->calls;
    const int32_t bad = 8;
    alignas(int32_t) unsigned char data[sizeof(int32_t) + 1]{};
    for (auto invalid : {Span<const int32_t>{&bad, 1},
                         {nullptr, 1},
                         {reinterpret_cast<const int32_t*>(data + 1), 1},
                         {prefix, 6}}) {
        bool rejected = false;
        try {
            (void)task.run({invalid}, {});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && dec->calls == calls, "invalid prefix reached engine");
    }
    for (internal::ConfigEntry entry : {internal::ConfigEntry{"temperature", 1e-100},
                                        {"top_p", 1.00000001},
                                        {"seed", std::int64_t{INT64_MAX}},
                                        {"eos_token_id", std::int64_t{8}},
                                        {"generation_mode", std::string_view{"block"}},
                                        {"use_chat_template", true}}) {
        bool rejected = false;
        try {
            (void)task.run({ids}, {&entry, 1});
        } catch (const internal::ConfigError&) {
            rejected = true;
        }
        check(rejected && dec->calls == calls, "invalid config reached engine");
    }
    dec->invalid_shape = true;
    bool bad_output = false;
    try {
        (void)task.run({ids}, {});
    } catch (const std::runtime_error&) {
        bad_output = true;
    }
    dec->invalid_shape = false;
    check(bad_output && task.run({ids}, {}).token_ids == first.token_ids, "state recovery");
    const auto empty = task.run({Span<const int32_t>{}}, {});
    check(empty.token_ids.empty() && empty.setup_ms == 0 && empty.prefill_ms == 0 &&
              empty.decode_ms == 0,
          "empty prefix or timing");
}
} // namespace
int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
