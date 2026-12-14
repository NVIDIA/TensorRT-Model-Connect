/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan/runtime/chat_templates.h"
#include "families/hunyuan/runtime/kv_cache.h"
#include "families/hunyuan/runtime/pipeline.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int32_t kVocabulary = 32;
constexpr int32_t kCacheLength = 256;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class TestTokenizer final : public trtmc::ITokenizer {
  public:
    mutable std::string seen;
    bool answer = false;
    std::vector<int32_t> encode(const std::string& prompt) const override {
        if (prompt.size() > 256 * 1024)
            throw std::runtime_error("oversized prefix reached tokenization");
        seen = prompt;
        if (!prompt.empty() && prompt.front() == '<')
            return {2, 2, 3};
        return prompt.empty() ? std::vector<int32_t>{} : std::vector<int32_t>{2, 3};
    }
    std::string decode(const std::vector<int32_t>& ids) const override {
        if (answer && !ids.empty())
            return "\\boxed{4}";
        std::string out;
        for (auto n : ids)
            out += std::to_string(n);
        return out;
    }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};

class CountingModule final : public trtmc::ITrtModule {
  public:
    explicit CountingModule(bool prefill, bool graphs)
        : prefill_(prefill), graphs_supported_(graphs),
          present_k_(prefill ? trtmc::DeviceTensor::zeros({kCacheLength, 1}, trtmc::DType::kFloat32,
                                                          nullptr)
                             : trtmc::DeviceTensor{}),
          present_v_(prefill ? trtmc::DeviceTensor::zeros({kCacheLength, 1}, trtmc::DType::kFloat32,
                                                          nullptr)
                             : trtmc::DeviceTensor{}),
          logits_(kVocabulary, -10.0F) {}

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        if (!prefill_ && cuda_graph_active())
            captured_ = true;
        const auto& ids = inputs.at("token_id");
        const auto* tokens = static_cast<const int32_t*>(ids.data);
        std::fill(logits_.begin(), logits_.end(), -10.0F);
        logits_[(tokens[ids.numel() - 1] + 1) % kVocabulary] = 10.0F;
        if (sampling) {
            logits_[8] = 10.0F;
            logits_[9] = 10.0F;
            logits_[10] = 10.0F;
        }
        return {{"logits",
                 {logits_.data(),
                  {1, kVocabulary},
                  wrong_logits ? trtmc::DType::kFloat16 : trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {
        ++prime_calls;
        captured_ = true;
    }
    void sync() override { require(cudaDeviceSynchronize() == cudaSuccess, "CUDA sync failed"); }
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override { enabled_ = true; }
    bool cuda_graph_active() const override { return graphs_supported_ && enabled_; }
    bool cuda_graph_captured() const override { return captured_; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override {
        return name == "token_id" || name == "position_id" || name == "attention_mask" ||
               name == "cache_k_0" || name == "cache_v_0";
    }
    bool has_output(const std::string& name) const override {
        return name == "logits" || name == "present_k_0" || name == "present_v_0";
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return name == "position_id" || name == "token_id" ? trtmc::DType::kInt32
                                                           : trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "cache_k_0" || name == "cache_v_0")
            return {kCacheLength, 1};
        if (name == "present_k_0" || name == "present_v_0")
            return {prefill_ ? kCacheLength : 1, 1};
        if (name == "attention_mask")
            return {1, kCacheLength + 1};
        if (name == "position_id")
            return {1};
        return {};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        if (name == "present_k_0")
            return const_cast<void*>(present_k_.data());
        if (name == "present_v_0")
            return const_cast<void*>(present_v_.data());
        return nullptr;
    }
    void bind_external(const std::string& name, void* pointer) override {
        if (name == "present_k_0" || name == "present_v_0")
            require(cudaMemsetAsync(pointer, 0, sizeof(float), nullptr) == cudaSuccess,
                    "initializing decoder K/V failed");
    }
    void bind_external(const std::string& name, void* pointer,
                       const std::vector<int64_t>&) override {
        bind_external(name, pointer);
    }
    int32_t input_rank(const std::string& name) const override {
        return name == "token_id" || name == "position_id" ? 1 : 2;
    }
    bool input_is_dynamic(const std::string&) const override { return prefill_; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return !prefill_ || (present_k_.ok() && present_v_.ok()); }
    void keep_alive(std::shared_ptr<void>) override {}

    bool sampling{}, wrong_logits{};
    int calls{0};
    int prime_calls{0};

  private:
    bool prefill_, graphs_supported_, enabled_{false}, captured_{false};
    trtmc::DeviceTensor present_k_, present_v_;
    std::vector<float> logits_;
};

void exercise_binding(bool mt2) {
    auto prefill = std::make_unique<CountingModule>(true, false);
    auto* observed = prefill.get();
    auto decoder = std::make_unique<CountingModule>(false, false);
    auto* steps = decoder.get();
    auto cache = std::make_unique<trtmc::HunyuanKvCache>(1, kCacheLength, 1, nullptr,
                                                         trtmc::DType::kFloat32);
    trtmc::HunyuanTextGenConfig cfg;
    cfg.vocab_size = kVocabulary;
    cfg.id_bos = 2;
    cfg.id_eos = 7;
    cfg.eos_token_ids = {7, 5};
    cfg.num_layers = 1;
    cfg.prefill_max_length = kCacheLength;
    cfg.primary_task = "text_continuation";
    const auto source =
        mt2 ? "<｜hy_User｜>{{ text }}<｜hy_Assistant｜>" : "<|startoftext|>{{ text }}<|extra_0|>";
    cfg.chat_template_format = trtmc::hunyuan_detect_chat_template_format(source);
    auto tokenizer = std::make_shared<TestTokenizer>();
    trtmc::HunyuanTextGenerationPipeline model(std::move(decoder), std::move(cache), cfg, tokenizer,
                                               std::move(prefill));
    const auto bindings = model.task_bindings();
    using Task = trtmc::internal::ITextContinuation;
    require(bindings.size() == 1 && bindings[0].key.id == Task::kTask &&
                bindings[0].key.major == 1 && bindings[0].key.minor == 0 &&
                model.task() == Task::kTask,
            "incorrect Task discovery");
    auto& task = *static_cast<Task*>(bindings[0].implementation);
    const std::int32_t prefix[] = {2, 3};
    const auto ids = trtmc::Span<const std::int32_t>{prefix};
    const trtmc::internal::ConfigEntry chat{"use_chat_template", true};
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, {&chat, 1});
        throw std::runtime_error("oversized raw prefix was accepted");
    } catch (const std::invalid_argument&) {
    }
    const auto first = task.run({std::string_view{"Hello"}}, {&chat, 1});
    require(tokenizer->seen ==
                    (mt2 ? "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_Assistant｜>"
                         : "<|startoftext|>Hello<|extra_0|>") &&
                first.token_ids == std::vector<int32_t>({4, 5}) && first.text == "45",
            "formatted text and checkpoint stop");
    require(task.run({ids}, {}).token_ids == first.token_ids, "raw IDs and isolated state");
    trtmc::internal::ConfigEntry replacement{"eos_token_id", std::int64_t{4}};
    require(task.run({ids}, {&replacement, 1}).token_ids == std::vector<int32_t>{4},
            "EOS override");
    tokenizer->answer = true;
    const trtmc::internal::ConfigEntry stop[] = {{"stop_on_boxed_answer", true},
                                                 {"stop_check_interval", std::int64_t{1}}};
    require(task.run({ids}, stop).token_ids == std::vector<int32_t>{4}, "decoded answer stop");
    const trtmc::internal::ConfigEntry periodic[] = {{"stop_on_boxed_answer", true},
                                                     {"stop_check_interval", int64_t{2}}};
    require(task.run({ids}, periodic).token_ids == first.token_ids,
            "periodic marker checks did not respect the configured interval");
    tokenizer->answer = false;
    const auto pc = observed->calls, dc = steps->calls;
    const std::int32_t invalid = kVocabulary;
    alignas(int32_t) unsigned char storage[sizeof(int32_t) + 1]{};
    for (auto bad : {trtmc::Span<const int32_t>{&invalid, 1},
                     {nullptr, 1},
                     {reinterpret_cast<const int32_t*>(storage + 1), 1},
                     {prefix, kCacheLength + 1}}) {
        bool rejected = false;
        try {
            (void)task.run({bad}, {});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected && pc == observed->calls && dc == steps->calls,
                "malformed IDs reached the engine");
    }
    for (trtmc::internal::ConfigEntry invalid_config :
         {chat,
          {"eos_token_id", std::int64_t{kVocabulary}},
          {"temperature", 1e-100},
          {"generation_mode", std::string_view{"diffusion"}},
          {"min_p", 1.00000001}}) {
        bool rejected = false;
        try {
            (void)task.run({ids}, {&invalid_config, 1});
        } catch (const trtmc::internal::ConfigError&) {
            rejected = true;
        }
        require(rejected && pc == observed->calls && dc == steps->calls,
                "invalid config reached the engine");
    }
    observed->wrong_logits = true;
    bool bad_logits = false;
    try {
        (void)task.run({ids}, {});
    } catch (const std::runtime_error&) {
        bad_logits = true;
    }
    require(bad_logits, "invalid prefill output type was consumed");
    observed->wrong_logits = false;
    observed->sampling = true;
    steps->sampling = true;
    trtmc::TextGenerationConfig legacy;
    legacy.max_new_tokens = 8;
    legacy.seed = 17;
    legacy.top_k = -1;
    legacy.top_p = 0.9F;
    legacy.min_p = 0.02F;
    legacy.temperature = 0.7F;
    legacy.repetition_penalty = 1.5F;
    const auto native = model.generate("Hello", legacy);
    trtmc::internal::ConfigEntry sampled[] = {{"max_new_tokens", int64_t{8}},
                                              {"seed", int64_t{17}},
                                              {"top_k", int64_t{-1}},
                                              {"top_p", 0.9},
                                              {"min_p", 0.02},
                                              {"temperature", 0.7},
                                              {"repetition_penalty", 1.5}};
    const auto semantic = task.run({ids}, sampled);
    require(semantic.token_ids == native.token_ids && semantic.text == native.text &&
                !semantic.token_ids.empty(),
            "seeded native sampling or positive compatibility penalty changed");
    sampled[1] = {"seed", int64_t{92}};
    require(task.run({ids}, sampled).token_ids != semantic.token_ids,
            "different seed failed to change a nondegenerate distribution");
    observed->sampling = false;
    steps->sampling = false;
    const auto empty = task.run({trtmc::Span<const int32_t>{}}, {});
    require(empty.token_ids.empty() && empty.setup_ms == 0.0 &&
                task.run({ids}, {}).token_ids == first.token_ids,
            "empty prefix and same-model recovery");
}
} // namespace

int main() {
    try {
        exercise_binding(false);
        exercise_binding(true);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
