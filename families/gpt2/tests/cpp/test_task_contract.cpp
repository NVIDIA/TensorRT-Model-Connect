/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gpt2/runtime/kv_cache.h"
#include "families/gpt2/runtime/pipeline.h"
#include "families/gpt2/runtime/tokenizer.h"
#include "trtmc/internal/config.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

class FakeTokenizer final : public trtmc::ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string& text) const override {
        std::vector<std::int32_t> ids;
        for (const unsigned char c : text) {
            ids.push_back(static_cast<std::int32_t>(c));
        }
        return ids;
    }
    std::string decode(const std::vector<std::int32_t>& ids) const override {
        std::string s;
        for (const auto id : ids) {
            s.push_back(static_cast<char>(id));
        }
        return s;
    }
    std::int32_t id_for_token(std::string_view) const override { return 0; }
    std::string token_for_id(std::int32_t) const override { return {}; }
};

class FakeTrtModule final : public trtmc::ITrtModule {
  public:
    inline static int calls = 0;
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto& tokens = inputs.at("token_id");
        const auto* ids = static_cast<const int32_t*>(tokens.data);
        const auto next = (ids[tokens.numel() - 1] + 1) % 256;
        std::fill(logits_.begin(), logits_.end(), -1000.0F);
        logits_[next] = 2.0F;
        logits_[(next + 1) % 256] = 1.5F;
        trtmc::Tensor result;
        result.data = logits_.data();
        result.shape = {256};
        result.dtype = trtmc::DType::kFloat32;
        return {{"logits", result}};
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
    bool has_input(const std::string& name) const override {
        return name == "attention_mask" || name == "cache_k_0" || name == "cache_v_0";
    }
    bool has_output(const std::string& name) const override {
        return name == "present_k_0" || name == "present_v_0";
    }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        if (name == "attention_mask")
            return {1, 1025};
        if (name == "cache_k_0" || name == "cache_v_0")
            return {1024, 1};
        return {1, 1};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return rows_.data(); }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    mutable std::array<float, 1024> rows_{};
    std::array<float, 256> logits_{};
};

std::unique_ptr<trtmc::Gpt2TextGenerationPipeline> make_pipeline() {
    trtmc::Gpt2TextGenConfig config;
    config.vocab_size = 256;
    config.id_bos = 255;
    config.id_eos = 255;
    config.num_layers = 1;
    config.prefill_max_length = 1024;

    auto decoder = std::make_unique<FakeTrtModule>();
    auto state = std::make_unique<trtmc::Gpt2KvCache>(1, 1024, 1, nullptr);
    auto tokenizer = std::make_shared<FakeTokenizer>();
    auto prefill = std::make_unique<FakeTrtModule>();

    return std::make_unique<trtmc::Gpt2TextGenerationPipeline>(
        std::move(decoder), std::move(state), config, tokenizer, std::move(prefill));
}

void test_task_bindings_and_metadata() {
    auto pipeline = make_pipeline();

    if (std::string_view(pipeline->task()) != trtmc::internal::ITextContinuation::kTask) {
        throw std::runtime_error("pipeline->task() mismatch");
    }

    auto bindings = pipeline->task_bindings();
    if (bindings.size() != 1) {
        throw std::runtime_error("expected exactly 1 task binding");
    }

    const auto& binding = bindings[0];
    const auto expected_key = trtmc::internal::contract_key<trtmc::internal::ITextContinuation>();
    if (binding.key.id != expected_key.id) {
        throw std::runtime_error("binding.key.id mismatch");
    }
    if (binding.key.major != expected_key.major || binding.key.minor != expected_key.minor) {
        throw std::runtime_error("binding version mismatch");
    }
    if (binding.implementation !=
        static_cast<const trtmc::internal::ITextContinuation*>(pipeline.get())) {
        throw std::runtime_error("binding.implementation pointer mismatch");
    }

    const std::vector<std::string> expected_fields = {
        "max_new_tokens",
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "seed",
        "eos_token_id",
        "generation_mode",
        "use_chat_template",
        "enable_thinking",
        "stop_on_boxed_answer",
        "stop_check_interval",
    };

    for (const auto& expected : expected_fields) {
        bool found = false;
        for (const auto& field : binding.fields) {
            if (field.name == expected) {
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("missing expected config field: " + expected);
        }
    }
}

void test_unknown_config_rejected() {
    auto pipeline = make_pipeline();
    trtmc::internal::ConfigEntry entries[] = {
        {"invalid_key", trtmc::internal::ConfigValue{static_cast<std::int64_t>(123)}},
    };
    trtmc::internal::ConfigView bad_cfg{entries, 1};
    trtmc::internal::TextContinuationRequest req{std::string_view("Hello")};

    bool caught = false;
    try {
        (void)pipeline->run(req, bad_cfg);
    } catch (const trtmc::internal::ConfigError&) {
        caught = true;
    }
    if (!caught) {
        throw std::runtime_error("expected ConfigError for unknown config key");
    }
}

void test_invalid_config_values_rejected() {
    auto pipeline = make_pipeline();
    trtmc::internal::TextContinuationRequest req{std::string_view("Hello")};

    auto check_rejected = [&](const char* name, trtmc::internal::ConfigValue val) {
        trtmc::internal::ConfigEntry entries[] = {{name, val}};
        trtmc::internal::ConfigView cfg{entries, 1};
        bool caught = false;
        try {
            (void)pipeline->run(req, cfg);
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error(std::string("expected invalid_argument for ") + name);
        }
    };

    check_rejected("max_new_tokens", trtmc::internal::ConfigValue{static_cast<std::int64_t>(0)});
    check_rejected("max_new_tokens", trtmc::internal::ConfigValue{static_cast<std::int64_t>(-1)});
    check_rejected("temperature", trtmc::internal::ConfigValue{-0.5});
    check_rejected("top_k", trtmc::internal::ConfigValue{static_cast<std::int64_t>(-1)});
    check_rejected("top_p", trtmc::internal::ConfigValue{-0.1});
    check_rejected("top_p", trtmc::internal::ConfigValue{1.5});
    check_rejected("min_p", trtmc::internal::ConfigValue{-0.01});
    check_rejected("min_p", trtmc::internal::ConfigValue{std::nextafter(1.0, 2.0)});
    check_rejected("generation_mode", std::string_view{"unsupported"});
    check_rejected("eos_token_id", trtmc::internal::ConfigValue{static_cast<std::int64_t>(-2)});
    check_rejected("eos_token_id", trtmc::internal::ConfigValue{static_cast<std::int64_t>(60000)});
    check_rejected("use_chat_template", trtmc::internal::ConfigValue{true});
    check_rejected("stop_check_interval",
                   trtmc::internal::ConfigValue{static_cast<std::int64_t>(0)});
}

void test_invalid_inputs_rejected() {
    auto pipeline = make_pipeline();

    // 1. Empty string prompt
    {
        trtmc::internal::TextContinuationRequest req{std::string_view("")};
        bool caught = false;
        try {
            (void)pipeline->run(req, {});
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error("expected invalid_argument for empty string prompt");
        }
    }

    // 2. Empty token IDs
    {
        trtmc::Span<const std::int32_t> empty_span{nullptr, 0};
        trtmc::internal::TextContinuationRequest req{empty_span};
        bool caught = false;
        try {
            (void)pipeline->run(req, {});
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error("expected invalid_argument for empty token IDs");
        }
    }

    // 3. Token ID out of bounds
    {
        const std::int32_t bad_tokens[] = {60000};
        trtmc::Span<const std::int32_t> span{bad_tokens, 1};
        trtmc::internal::TextContinuationRequest req{span};
        bool caught = false;
        try {
            (void)pipeline->run(req, {});
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error("expected invalid_argument for out-of-vocab token ID");
        }
    }

    // 4. use_chat_template with raw token IDs
    {
        trtmc::internal::ConfigEntry entries[] = {
            {"use_chat_template", trtmc::internal::ConfigValue{true}},
        };
        trtmc::internal::ConfigView cfg{entries, 1};
        const std::int32_t tokens[] = {1, 2, 3};
        trtmc::Span<const std::int32_t> span{tokens, 3};
        trtmc::internal::TextContinuationRequest req{span};
        bool caught = false;
        try {
            (void)pipeline->run(req, cfg);
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error(
                "expected invalid_argument for use_chat_template with token IDs");
        }
    }

    // 5. Sequence length exceeding capacity
    {
        std::vector<std::int32_t> long_tokens(2048, 10);
        trtmc::Span<const std::int32_t> span{long_tokens.data(), long_tokens.size()};
        trtmc::internal::TextContinuationRequest req{span};
        bool caught = false;
        try {
            (void)pipeline->run(req, {});
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error(
                "expected invalid_argument for prompt length exceeding max sequence length");
        }
    }
}

void test_successful_continuation_after_rejection() {
    auto pipeline = make_pipeline();
    auto bindings = pipeline->task_bindings();
    auto* task = static_cast<trtmc::internal::ITextContinuation*>(bindings.front().implementation);
    const std::int32_t ids[] = {'A'};
    trtmc::internal::ConfigEntry config[] = {{"max_new_tokens", std::int64_t{3}},
                                             {"eos_token_id", std::int64_t{'C'}}};
    try {
        (void)task->run({std::string_view{}}, {});
        throw std::runtime_error("empty prefix was accepted");
    } catch (const std::invalid_argument&) {
    }
    alignas(std::int32_t) unsigned char storage[sizeof(std::int32_t) + 1]{};
    const auto misaligned = reinterpret_cast<const std::int32_t*>(storage + 1);
    const auto before = FakeTrtModule::calls;
    for (const std::int32_t* ptr : {static_cast<const std::int32_t*>(nullptr), misaligned}) {
        try {
            (void)task->run({trtmc::Span<const std::int32_t>{ptr, 1}}, {});
            throw std::runtime_error("invalid token-ID storage was accepted");
        } catch (const std::invalid_argument&) {
        }
    }
    if (FakeTrtModule::calls != before)
        throw std::runtime_error("invalid token-ID storage reached the engine");
    for (const trtmc::internal::TextContinuationRequest req :
         {trtmc::internal::TextContinuationRequest{std::string_view{"A"}},
          trtmc::internal::TextContinuationRequest{trtmc::Span<const std::int32_t>{ids, 1}}}) {
        const auto result = task->run(req, {config, 2});
        if (result.text != "BC" || result.token_ids != std::vector<std::int32_t>{'B', 'C'})
            throw std::runtime_error("UTF-8 or token prefix produced the wrong continuation");
    }
    const std::string full(1024, 'A');
    if (task->run({std::string_view{full}}, {}).text != "B")
        throw std::runtime_error("a full prefix must return the token predicted by prefill");
    trtmc::internal::ConfigEntry sampling[] = {{"max_new_tokens", std::int64_t{8}},
                                               {"top_k", std::int64_t{2}},
                                               {"seed", std::int64_t{42}},
                                               {"top_p", 1.0},
                                               {"min_p", 0.1}};
    const auto first = task->run({std::string_view{"A"}}, {sampling, 5});
    if (first.token_ids.size() != 8 ||
        first.token_ids != task->run({std::string_view{"A"}}, {sampling, 5}).token_ids)
        throw std::runtime_error("seeded sampling did not reproduce all eight tokens");
}
} // namespace

// The real KV cache can use host allocations in this CPU-only test executable.
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** ptr, std::size_t count) {
    *ptr = std::calloc(1, count);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, std::size_t count,
                                                 cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, count);
    return cudaSuccess;
}

int main() {
    try {
        test_task_bindings_and_metadata();
        test_unknown_config_rejected();
        test_invalid_config_values_rejected();
        test_invalid_inputs_rejected();
        test_successful_continuation_after_rejection();
        std::cout << "gpt2_task_contract: all tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gpt2_task_contract failure: " << error.what() << '\n';
        return 1;
    }
}
