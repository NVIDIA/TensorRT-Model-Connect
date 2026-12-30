/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// =============================================================================
// ISO 26262 Traceability
// =============================================================================
// Trace ID:       UT-REC-CPP-02
// Architecture:   ARCH-FAC-001
// Unit Design:    UD-REC-01
// Intent:         RecurrentPipeline with Mamba and RWKV recurrent state
// Preconditions:  TRT + CUDA GPU available, mock engines
// Postconditions: Pipeline generates tokens with correct recurrent state management
// =============================================================================

// =============================================================================
// Test suite: RecurrentPipeline (Mamba, RWKV)
// =============================================================================
//
// Tests the RecurrentPipeline with mock engines and recurrent state.
// =============================================================================

#include "core/runtime/primitives/trt_common.h"
#include "core/runtime/tensorrt/trt_module_impl.h"
#include "families/rwkv/runtime/pipeline.h"
#include "families/rwkv/runtime/recurrent_state.h"
#include "trtmc/runtime/trt_module.h"

#include <NvInfer.h>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

static int failures = 0;
static bool skipped = false;

static void check(bool condition, const char* test_name) {
    if (!condition) {
        std::cerr << "FAIL: " << test_name << '\n';
        ++failures;
    }
}

// A test body that bails out has verified nothing, so it is a skip and not a
// pass. ctest reads 77 through this target's SKIP_RETURN_CODE.
static void skip(const char* what) {
    std::cerr << "SKIP: " << what << '\n';
    skipped = true;
}

static trtmc::TrtLogger g_logger;

class RecordingTokenizer final : public trtmc::ITokenizer {
  public:
    std::vector<int32_t> encode(const std::string& text) const override {
        last_text = text;
        return {1, 0};
    }

    std::string decode(const std::vector<int32_t>& ids) const override {
        std::string out;
        for (int32_t id : ids)
            out += token_for_id(id);
        return out;
    }

    int32_t id_for_token(std::string_view token) const override {
        if (token == "<bos>")
            return 1;
        if (token == "Paris")
            return 2;
        return 0;
    }

    std::string token_for_id(int32_t id) const override {
        if (id == 2)
            return "Paris";
        return "";
    }

    mutable std::string last_text;
};

// Mock decoder: token_id[1] → logits[4] = constant [0.1, 0.2, 0.9, 0.3]
static trtmc::TrtUniquePtr<nvinfer1::ICudaEngine> build_mock_decoder() {
    auto builder = trtmc::TrtUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(g_logger));
    if (!builder)
        return nullptr;
    auto network = trtmc::TrtUniquePtr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
    auto config = trtmc::TrtUniquePtr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1 << 20);

    auto* inp = network->addInput("token_id", nvinfer1::DataType::kINT32, nvinfer1::Dims{1, {1}});
    float const_logits[4] = {0.1f, 0.2f, 0.9f, 0.3f};
    auto* cst = network->addConstant(
        nvinfer1::Dims{1, {4}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, const_logits, 4});
    cst->getOutput(0)->setName("logits");
    network->markOutput(*cst->getOutput(0));

    // Use input so it's not optimized away
    auto* id = network->addIdentity(*inp);
    id->getOutput(0)->setName("_unused");

    auto plan = trtmc::TrtUniquePtr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan)
        return nullptr;
    auto rt = trtmc::TrtUniquePtr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(g_logger));
    return trtmc::TrtUniquePtr<nvinfer1::ICudaEngine>(
        rt->deserializeCudaEngine(plan->data(), plan->size()));
}

static void test_mamba_pipeline() {
    auto engine = build_mock_decoder();
    if (!engine) {
        skip("can't build engine");
        return;
    }

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    auto module = std::make_unique<trtmc::TrtModuleImpl>(engine.get(),
                                                         engine->createExecutionContext(), stream);

    // Mamba: 2 state specs, 1 layer
    std::vector<trtmc::RwkvRecurrentState::TensorSpec> specs = {
        {"conv_state", {12}},
        {"ssm_state", {32}},
    };
    auto rs = std::make_unique<trtmc::RwkvRecurrentState>(1, specs, stream);

    trtmc::RecurrentGenConfig cfg;
    cfg.vocab_size = 4;
    cfg.id_eos = 2; // argmax=2=eos

    trtmc::RecurrentPipeline pipeline(std::move(module), std::move(rs), cfg, stream,
                                      "MambaPipeline", std::make_shared<RecordingTokenizer>());
    const int32_t prefix[] = {1};
    const trtmc::internal::ConfigEntry options[] = {{"max_new_tokens", std::int64_t{5}}};
    const auto result = pipeline.run({trtmc::Span<const int32_t>{prefix}}, options);
    check(result.token_ids == std::vector<int32_t>{2} && result.text == "Paris",
          "stop after the generated EOS, excluding the prefix");

    cudaStreamDestroy(stream);
}

static void test_rwkv_pipeline() {
    auto engine = build_mock_decoder();
    if (!engine) {
        skip("can't build engine");
        return;
    }

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    auto module = std::make_unique<trtmc::TrtModuleImpl>(engine.get(),
                                                         engine->createExecutionContext(), stream);

    // RWKV: 5 state specs, 2 layers
    std::vector<trtmc::RwkvRecurrentState::TensorSpec> specs = {
        {"attn_state", {8}}, {"ff_state", {8}},  {"num_state", {8}},
        {"den_state", {8}},  {"max_state", {8}},
    };
    auto rs = std::make_unique<trtmc::RwkvRecurrentState>(2, specs, stream);

    trtmc::RecurrentGenConfig cfg;
    cfg.vocab_size = 4;
    cfg.id_eos = 99; // never hit

    trtmc::RecurrentPipeline pipeline(std::move(module), std::move(rs), cfg, stream, "RwkvPipeline",
                                      std::make_shared<RecordingTokenizer>());
    const auto bindings = pipeline.task_bindings();
    check(pipeline.task() == trtmc::internal::ITextContinuation::kTask && bindings.size() == 1 &&
              bindings[0].key.id == pipeline.task() &&
              bindings[0].implementation ==
                  static_cast<trtmc::internal::ITextContinuation*>(&pipeline),
          "RWKV exposes its continuation interface");

    const int32_t prefix[] = {0};
    const trtmc::internal::ConfigEntry options[] = {{"max_new_tokens", std::int64_t{3}}};
    const auto result = pipeline.run({trtmc::Span<const int32_t>{prefix}}, options);
    check(result.token_ids == std::vector<int32_t>({2, 2, 2}) && result.text == "ParisParisParis",
          "all three continuation tokens and no input token");
    check(result.prefill_ms > 0 && result.decode_ms > 0, "continuation timings");
    const trtmc::internal::ConfigEntry stop[] = {{"eos_token_id", std::int64_t{2}}};
    const auto second = pipeline.run({std::string_view{"test"}}, stop);
    check(second.token_ids == std::vector<int32_t>{2}, "per-request EOS override");

    cudaStreamDestroy(stream);
}

static void test_generate_applies_chat_template() {
    auto engine = build_mock_decoder();
    if (!engine) {
        skip("can't build engine");
        return;
    }

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    auto module = std::make_unique<trtmc::TrtModuleImpl>(engine.get(),
                                                         engine->createExecutionContext(), stream);
    std::vector<trtmc::RwkvRecurrentState::TensorSpec> specs = {
        {"conv_state", {12}},
        {"ssm_state", {32}},
    };
    auto rs = std::make_unique<trtmc::RwkvRecurrentState>(1, specs, stream);

    trtmc::RecurrentGenConfig cfg;
    cfg.vocab_size = 4;
    cfg.id_bos = 1;
    cfg.id_eos = 2;
    cfg.chat_template_format = "chatml";

    auto tokenizer = std::make_shared<RecordingTokenizer>();
    trtmc::RecurrentPipeline pipeline(std::move(module), std::move(rs), cfg, stream,
                                      "MambaPipeline", tokenizer);

    const trtmc::internal::ConfigEntry options[] = {{"max_new_tokens", std::int64_t{1}},
                                                    {"use_chat_template", true},
                                                    {"enable_thinking", false}};
    const auto result = pipeline.run({std::string_view{"What is the capital of France?"}}, options);

    check(result.text == "Paris", "chat template: generated text decodes");
    check(tokenizer->last_text.find("<|im_start|>user\n") != std::string::npos,
          "chat template: user prefix");
    check(tokenizer->last_text.find("What is the capital of France?") != std::string::npos,
          "chat template: prompt retained");
    check(tokenizer->last_text.find("<think>\n\n</think>\n\n") != std::string::npos,
          "chat template: no-thinking block is closed");

    cudaStreamDestroy(stream);
}

static void test_argmax_recurrent() {
    std::vector<float> v = {-1.0f, 5.0f, 3.0f};
    trtmc::RwkvSamplingParams params;
    auto sampler = trtmc::create_rwkv_sampler(params);
    check(sampler->sample(v.data(), static_cast<int32_t>(v.size()), params).token_id == 1,
          "argmax = 1");
}

int main() {
    test_argmax_recurrent();
    test_mamba_pipeline();
    test_rwkv_pipeline();
    test_generate_applies_chat_template();
    if (failures > 0) {
        std::cerr << failures << " FAILED\n";
        return failures;
    }
    return skipped ? 77 : 0;
}
