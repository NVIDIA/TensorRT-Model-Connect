/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lfm3/runtime/conv_state.h"
#include "families/lfm3/runtime/hybrid_state.h"
#include "families/lfm3/runtime/kv_cache.h"
#include "families/lfm3/runtime/pipeline.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

class FakeLfm3Module final : public trtmc::ITrtModule {
  public:
    struct Call {
        int32_t token{0};
        int32_t position{0};
        int32_t write_index{0};
        int32_t kv_length{0};
    };

    FakeLfm3Module(cudaStream_t stream, trtmc::DType state_dtype, int32_t vocab_size = 6)
        : stream_(stream), state_dtype_(state_dtype), vocab_size_(vocab_size),
          device_logits_({vocab_size}, trtmc::DType::kFloat32, stream) {
        add("token_id", {1}, trtmc::DType::kInt32, true);
        add("position_id", {1}, trtmc::DType::kInt32, true);
        add("cache_write_indices", {1}, trtmc::DType::kInt32, true);
        add("key_value_lengths", {1}, trtmc::DType::kInt32, true);
        add("cache_k_0", {1, 2, 8, 4}, state_dtype_, true);
        add("cache_v_0", {1, 2, 8, 4}, state_dtype_, true);
        add("present_k_0", {1, 2, 8, 4}, state_dtype_, false);
        add("present_v_0", {1, 2, 8, 4}, state_dtype_, false);
        add("conv_state_0", {4, 3}, state_dtype_, true);
        add("present_conv_0", {4, 3}, state_dtype_, false);
        add("logits", {vocab_size}, trtmc::DType::kFloat32, false);
        bindings_["logits"] = device_logits_.data();
    }

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        forward_async(inputs);
        sync();
        return {};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}

    void forward_async(const trtmc::TensorMap& inputs) override {
        calls.push_back(Call{scalar(inputs, "token_id"), scalar(inputs, "position_id"),
                             scalar(inputs, "cache_write_indices"),
                             scalar(inputs, "key_value_lengths")});
        std::vector<float> logits(static_cast<std::size_t>(vocab_size_), -10.0F);
        logits[2] = 10.0F;
        if (two_choices)
            logits[3] = 10.0F;
        device_logits_.copy_from_host(logits.data());
        const auto present = bindings_.find("present_conv_0");
        if (present != bindings_.end()) {
            cudaMemsetAsync(present->second, 0x2A, 4U * 3U * trtmc::dtype_size(state_dtype_),
                            stream_);
        }
    }

    void sync() override { cudaStreamSynchronize(stream_); }
    cudaStream_t stream() const override { return stream_; }
    void enable_cuda_graph() override { graph_enabled_ = true; }
    bool cuda_graph_active() const override { return graph_enabled_; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override { return has(name, true); }
    bool has_output(const std::string& name) const override { return has(name, false); }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return entries_.at(name).dtype;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        const auto found = entries_.find(name);
        return found == entries_.end() ? std::vector<int64_t>{} : found->second.shape;
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return tensor_shape(name);
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string& name) const override {
        const auto found = bindings_.find(name);
        return found == bindings_.end() ? nullptr : found->second;
    }
    void bind_external(const std::string& name, void* pointer) override {
        bindings_[name] = pointer;
        if (name == "cache_k_0")
            bindings_["present_k_0"] = pointer;
        if (name == "cache_v_0")
            bindings_["present_v_0"] = pointer;
    }
    void bind_external(const std::string& name, void* pointer,
                       const std::vector<int64_t>&) override {
        bind_external(name, pointer);
    }
    int32_t input_rank(const std::string& name) const override {
        return has_input(name) ? static_cast<int32_t>(tensor_shape(name).size()) : 0;
    }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return stream_ != nullptr && device_logits_.ok(); }
    void keep_alive(std::shared_ptr<void> resource) override {
        resources_.push_back(std::move(resource));
    }

    void set_tensor(const std::string& name, std::vector<int64_t> shape, trtmc::DType dtype) {
        auto& entry = entries_.at(name);
        entry.shape = std::move(shape);
        entry.dtype = dtype;
    }

    std::vector<Call> calls;
    bool two_choices{false};

  private:
    struct Entry {
        std::vector<int64_t> shape;
        trtmc::DType dtype;
        bool input;
    };

    void add(std::string name, std::vector<int64_t> shape, trtmc::DType dtype, bool input) {
        entries_.emplace(std::move(name), Entry{std::move(shape), dtype, input});
    }
    bool has(const std::string& name, bool input) const {
        const auto found = entries_.find(name);
        return found != entries_.end() && found->second.input == input;
    }
    static int32_t scalar(const trtmc::TensorMap& inputs, const std::string& name) {
        return *static_cast<const int32_t*>(inputs.at(name).data);
    }

    cudaStream_t stream_{nullptr};
    trtmc::DType state_dtype_;
    int32_t vocab_size_{0};
    trtmc::DeviceTensor device_logits_;
    bool graph_enabled_{false};
    std::unordered_map<std::string, Entry> entries_;
    std::unordered_map<std::string, void*> bindings_;
    std::vector<std::shared_ptr<void>> resources_;
};

class RecordingTokenizer final : public trtmc::ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& text) const override {
        last_text = text;

        return {1, 4};
    }
    std::string decode(const std::vector<int32_t>&) const override { return "decoded"; }
    int32_t id_for_token(std::string_view token) const override {
        return token == "<|startoftext|>" ? 1 : -1;
    }
    std::string token_for_id(int32_t id) const override { return id == 1 ? "<|startoftext|>" : ""; }

    mutable std::string last_text;
};

void test_native_kv_and_double_buffered_conv(cudaStream_t stream) {
    FakeLfm3Module module(stream, trtmc::DType::kFloat16);
    auto kv = std::make_unique<trtmc::Lfm3KvCache>(1, 8, 2, 4, stream, trtmc::DType::kFloat16);
    auto conv = std::make_unique<trtmc::Lfm3ConvState>(1, 4, 3, stream, trtmc::DType::kFloat16);
    auto* kv_ptr = kv.get();
    auto* conv_ptr = conv.get();
    trtmc::Lfm3HybridState state(std::move(kv), std::move(conv));
    state.bind_to(module);

    check(module.device_ptr("cache_k_0") == kv_ptr->cache_k(0).data() &&
              module.device_ptr("present_k_0") == kv_ptr->cache_k(0).data(),
          "native KV input/output aliases one allocation");
    check(module.device_ptr("conv_state_0") == conv_ptr->state(0).data() &&
              module.device_ptr("present_conv_0") == conv_ptr->present(0).data() &&
              conv_ptr->state(0).data() != conv_ptr->present(0).data(),
          "convolution state keeps stable double buffers");

    trtmc::TensorMap inputs;
    state.prepare_step(inputs);
    int32_t token = 4;
    inputs["token_id"] = trtmc::Tensor{&token, {1}, trtmc::DType::kInt32};
    check(inputs.count("attention_mask") == 0, "native path has no dense attention mask");
    check(*static_cast<int32_t*>(inputs.at("position_id").data) == 0 &&
              *static_cast<int32_t*>(inputs.at("cache_write_indices").data) == 0 &&
              *static_cast<int32_t*>(inputs.at("key_value_lengths").data) == 1,
          "first-step native KV metadata is correct");

    module.forward_async(inputs);
    module.sync();
    state.advance();
    std::vector<unsigned char> copied(conv_ptr->state(0).nbytes());
    conv_ptr->state(0).copy_to_host(copied.data());
    check(std::all_of(copied.begin(), copied.end(),
                      [](unsigned char value) { return value == 0x2A; }),
          "advance copies present convolution state into stable input storage");
    check(state.position() == 1, "hybrid state advances in lockstep");

    state.reset();
    std::fill(copied.begin(), copied.end(), 0xFF);
    conv_ptr->state(0).copy_to_host(copied.data());
    check(std::all_of(copied.begin(), copied.end(), [](unsigned char value) { return value == 0; }),
          "reset clears recurrent convolution history");
}

void test_native_contract_rejection_and_capacity(cudaStream_t stream) {
    {
        FakeLfm3Module malformed(stream, trtmc::DType::kFloat16);
        malformed.set_tensor("key_value_lengths", {2}, trtmc::DType::kInt32);
        trtmc::Lfm3KvCache cache(1, 8, 2, 4, stream, trtmc::DType::kFloat16);
        bool rejected = false;
        try {
            cache.bind_to(malformed);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "native KV rejects malformed scalar metadata");
    }

    {
        FakeLfm3Module module(stream, trtmc::DType::kFloat16);
        trtmc::Lfm3KvCache cache(1, 8, 2, 4, stream, trtmc::DType::kFloat16);
        cache.bind_to(module);
        for (int32_t position = 0; position < 8; ++position) {
            trtmc::TensorMap inputs;
            cache.prepare_step(inputs);
            cache.advance();
        }
        bool rejected = false;
        try {
            trtmc::TensorMap inputs;
            cache.prepare_step(inputs);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && cache.position() == 8,
              "native KV rejects writes beyond fixed capacity without progression");
    }

    {
        FakeLfm3Module module(stream, trtmc::DType::kBFloat16);
        auto kv = std::make_unique<trtmc::Lfm3KvCache>(1, 8, 2, 4, stream, trtmc::DType::kBFloat16);
        auto conv =
            std::make_unique<trtmc::Lfm3ConvState>(1, 4, 3, stream, trtmc::DType::kBFloat16);
        trtmc::Lfm3HybridState state(std::move(kv), std::move(conv));
        state.bind_to(module);
        check(state.ok(), "hybrid state preserves BF16 engine storage precision");
    }
}

void test_pipeline_uses_safe_one_token_progression(cudaStream_t stream) {
    auto module = std::make_unique<FakeLfm3Module>(stream, trtmc::DType::kFloat16);
    module->set_tensor("logits", {1, 6}, trtmc::DType::kFloat32);
    auto* trace = module.get();
    auto kv = std::make_unique<trtmc::Lfm3KvCache>(1, 8, 2, 4, stream, trtmc::DType::kFloat16);
    auto conv = std::make_unique<trtmc::Lfm3ConvState>(1, 4, 3, stream, trtmc::DType::kFloat16);
    auto state = std::make_unique<trtmc::Lfm3HybridState>(std::move(kv), std::move(conv));

    trtmc::Lfm3TextGenConfig config;
    config.vocab_size = 6;
    config.id_eos = 5;
    config.id_eos_ids = {5};
    trtmc::Lfm3TextGenerationPipeline pipeline(std::move(module), std::move(state), config, stream);

    trtmc::TextGenerationConfig request;
    request.max_new_tokens = 2;
    request.temperature = 0.0F;
    const auto result = pipeline.generate_ids({4, 1}, request);
    check(result.token_ids == std::vector<int32_t>({4, 1, 2, 2}),
          "pipeline generates expected deterministic continuation");
    check(trace->calls.size() == 3, "two prompt tokens plus one decode token execute");
    if (trace->calls.size() == 3) {
        for (std::size_t index = 0; index < trace->calls.size(); ++index) {
            const auto& call = trace->calls[index];
            check(call.position == static_cast<int32_t>(index) &&
                      call.write_index == static_cast<int32_t>(index) &&
                      call.kv_length == static_cast<int32_t>(index + 1),
                  "pipeline progresses native KV one token at a time");
        }
    }
}

void test_pipeline_preserves_tokenizer_framing(cudaStream_t stream) {
    auto module = std::make_unique<FakeLfm3Module>(stream, trtmc::DType::kFloat16);
    auto* trace = module.get();
    auto kv = std::make_unique<trtmc::Lfm3KvCache>(1, 8, 2, 4, stream, trtmc::DType::kFloat16);
    auto conv = std::make_unique<trtmc::Lfm3ConvState>(1, 4, 3, stream, trtmc::DType::kFloat16);
    auto state = std::make_unique<trtmc::Lfm3HybridState>(std::move(kv), std::move(conv));
    auto tokenizer = std::make_shared<RecordingTokenizer>();

    trtmc::Lfm3TextGenConfig config;
    config.vocab_size = 6;
    config.id_bos = 1;
    config.id_eos = 5;
    config.id_eos_ids = {5};
    config.chat_template_format = "chatml";
    trtmc::Lfm3TextGenerationPipeline pipeline(std::move(module), std::move(state), config, stream,
                                               tokenizer);

    const auto bindings = pipeline.task_bindings();
    using Task = trtmc::internal::ITextContinuation;
    check(bindings.size() == 1 && bindings.front().key.id == Task::kTask &&
              bindings.front().key.major == 1 && bindings.front().key.minor == 0 &&
              bindings.front().implementation == static_cast<Task*>(&pipeline),
          "loaded LFM3 exposes text_continuation v1.0");
    auto& task = *static_cast<Task*>(bindings.front().implementation);
    trtmc::internal::ConfigEntry config_fields[] = {
        {"max_new_tokens", std::int64_t{1}}, {"temperature", 0.0}, {"use_chat_template", true}};
    const std::string oversized(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{oversized}}, config_fields);
        throw std::runtime_error("oversized raw prefix accepted");
    } catch (const std::invalid_argument&) {
    }
    (void)task.run({std::string_view{"Who are you?"}}, config_fields);
    const std::string expected = "<|startoftext|><|im_start|>user\nWho are you?<|im_end|>\n"
                                 "<|im_start|>assistant\n<think>";
    check(tokenizer->last_text == expected, "pipeline renders exact LFM3 ChatML text");
    check(trace->calls.size() == 2 && trace->calls[0].token == 1 && trace->calls[1].token == 4,
          "chat path preserves tokenizer framing before prefill");

    config_fields[2].value = false;
    (void)task.run({std::string_view{"<|startoftext|><|im_start|>user\nraw tool prompt"}},
                   config_fields);
    check(trace->calls.size() == 4 && trace->calls[2].token == 1 && trace->calls[3].token == 4,
          "already-rendered raw prompt preserves tokenizer framing");
    const auto before = trace->calls.size();
    const int32_t invalid[] = {6};
    bool rejected = false;
    try {
        (void)task.run({trtmc::Span<const int32_t>{invalid}}, config_fields);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && trace->calls.size() == before,
          "invalid vocabulary ID is rejected before inference");
    const int32_t source[] = {1, 4};
    const auto output = task.run({trtmc::Span<const int32_t>{source}}, config_fields);
    check(output.token_ids.size() == 1 && trace->calls[before].position == 0 &&
              trace->calls[before + 1].position == 1,
          "raw token input starts fresh hybrid state");
    trace->two_choices = true;
    const trtmc::internal::ConfigEntry sampling[] = {
        {"max_new_tokens", int64_t{6}}, {"top_k", int64_t{2}}, {"seed", int64_t{42}},
        {"temperature", 0.8},           {"top_p", 0.0},        {"min_p", 0.1},
        {"repetition_penalty", 1.01}};
    const auto sampled = task.run({trtmc::Span<const int32_t>{source}}, sampling);
    check(sampled.token_ids.size() == 6 &&
              std::find(sampled.token_ids.begin(), sampled.token_ids.end(), 2) !=
                  sampled.token_ids.end() &&
              std::find(sampled.token_ids.begin(), sampled.token_ids.end(), 3) !=
                  sampled.token_ids.end() &&
              sampled.token_ids ==
                  task.run({trtmc::Span<const int32_t>{source}}, sampling).token_ids,
          "seeded sampling honors the native zero top-p sentinel and resets each request");
    const auto full_vocabulary = [&](std::int64_t top_k) {
        const trtmc::internal::ConfigEntry controls[] = {{"max_new_tokens", std::int64_t{6}},
                                                         {"top_k", top_k},
                                                         {"seed", std::int64_t{42}},
                                                         {"temperature", 0.8}};
        return task.run({trtmc::Span<const int32_t>{source}}, controls).token_ids;
    };
    const auto all = full_vocabulary(0);
    check(!all.empty() && full_vocabulary(-1) == all && full_vocabulary(INT32_MIN) == all,
          "nonpositive native top-k must keep full-vocabulary sampling");
    const auto sampled_calls = trace->calls.size();
    for (auto invalid_config :
         {trtmc::internal::ConfigEntry{"top_p", 1.0000000001},
          trtmc::internal::ConfigEntry{"repetition_penalty", 1.0e-100},
          trtmc::internal::ConfigEntry{"seed", int64_t{INT64_MAX}},
          trtmc::internal::ConfigEntry{"generation_mode", std::string_view{oversized}},
          trtmc::internal::ConfigEntry{"use_chat_template", true}}) {
        const trtmc::internal::ConfigEntry options[] = {{"max_new_tokens", int64_t{1}},
                                                        invalid_config};
        try {
            (void)task.run({trtmc::Span<const int32_t>{source}}, options);
            check(false, "invalid token-prefix configuration accepted");
        } catch (const trtmc::internal::ConfigError&) {
        }
    }
    alignas(int32_t) unsigned char invalid_storage[sizeof(int32_t) + 1]{};
    const auto* unaligned = reinterpret_cast<const int32_t*>(invalid_storage + 1);
    try {
        (void)task.run({trtmc::Span<const int32_t>{unaligned, 1}}, config_fields);
        check(false, "misaligned token prefix accepted");
    } catch (const std::invalid_argument&) {
    }
    check(trace->calls.size() == sampled_calls, "invalid configurations must not execute decoder");
    trace->two_choices = false;
    const trtmc::internal::ConfigEntry stop[] = {{"max_new_tokens", int64_t{4}},
                                                 {"eos_token_id", int64_t{2}}};
    check(task.run({trtmc::Span<const int32_t>{source}}, stop).token_ids == std::vector<int32_t>{2},
          "EOS override ends on its emitted token after rejected requests");
}

void test_pipeline_rejects_logits_contract_mismatch(cudaStream_t stream) {
    const auto make_state = [&] {
        auto kv = std::make_unique<trtmc::Lfm3KvCache>(1, 8, 2, 4, stream, trtmc::DType::kFloat16);
        auto conv = std::make_unique<trtmc::Lfm3ConvState>(1, 4, 3, stream, trtmc::DType::kFloat16);
        return std::make_unique<trtmc::Lfm3HybridState>(std::move(kv), std::move(conv));
    };
    const auto make_config = [] {
        trtmc::Lfm3TextGenConfig config;
        config.vocab_size = 6;
        config.id_eos = 5;
        config.id_eos_ids = {5};
        return config;
    };
    trtmc::TextGenerationConfig request;
    request.max_new_tokens = 1;
    request.temperature = 0.0F;

    {
        auto module = std::make_unique<FakeLfm3Module>(stream, trtmc::DType::kFloat16);
        module->set_tensor("logits", {5}, trtmc::DType::kFloat32);
        trtmc::Lfm3TextGenerationPipeline pipeline(std::move(module), make_state(), make_config(),
                                                   stream);
        bool rejected = false;
        try {
            (void)pipeline.generate_ids({1}, request);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "pipeline rejects logits shape smaller than configured vocabulary");
    }

    {
        auto module = std::make_unique<FakeLfm3Module>(stream, trtmc::DType::kFloat16);
        module->set_tensor("logits", {6}, trtmc::DType::kFloat16);
        trtmc::Lfm3TextGenerationPipeline pipeline(std::move(module), make_state(), make_config(),
                                                   stream);
        bool rejected = false;
        try {
            (void)pipeline.generate_ids({1}, request);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "pipeline rejects non-FP32 logits before device copy");
    }
}

} // namespace

int main() {
#ifndef TRTMC_LFM3_HOST_BUFFER_TEST
    if (!std::filesystem::exists("/dev/nvidiactl")) {
        std::cout << "SKIP: CUDA device is unavailable\n";
        return 77;
    }
#endif
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "FAIL: unable to create CUDA stream\n";
        return 1;
    }
    test_native_kv_and_double_buffered_conv(stream);
    test_native_contract_rejection_and_capacity(stream);
    test_pipeline_uses_safe_one_token_progression(stream);
    test_pipeline_preserves_tokenizer_framing(stream);
    test_pipeline_rejects_logits_contract_mismatch(stream);
    cudaStreamDestroy(stream);
    return failures;
}
