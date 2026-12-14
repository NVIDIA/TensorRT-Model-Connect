/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama/runtime/kv_cache.h"
#include "families/llama/runtime/pipeline.h"
#include "families/llama/tests/cpp/native_kv_cache_contract_test.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace trtmc;
using namespace trtmc::test;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

class Tokenizer final : public ITokenizer {
  public:
    std::size_t max_width = 16;
    std::size_t max_input_bytes_per_token() const noexcept override { return max_width; }
    std::vector<int32_t> encode(const std::string& prompt) const override {
        require(prompt == "prefix" ||
                    prompt == "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nprefix"
                              "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                "unexpected raw or templated prefix");
        return {10, 11, 12, 13, 14};
    }
    std::string decode(const std::vector<int32_t>& tokens) const override {
        require(tokens == std::vector<int32_t>({4, 5}), "unexpected suffix");
        return "suffix";
    }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};

class OutputFixture final : public NativeKvModuleStub {
  public:
    using NativeKvModuleStub::NativeKvModuleStub;
    enum class Fault { none, type, width, missing };
    Fault fault{Fault::none};
    TensorMap forward(const TensorMap& inputs) override {
        auto outputs = NativeKvModuleStub::forward(inputs);
        auto& logits = outputs.at("logits");
        if (fault == Fault::type)
            logits.dtype = DType::kFloat16;
        else if (fault == Fault::width)
            ++logits.shape.back();
        else if (fault == Fault::missing)
            logits.data = nullptr;
        return outputs;
    }
};

void check_continuation() {
    auto prefill_trace = std::make_shared<NativeKvTrace>();
    auto decode_trace = std::make_shared<NativeKvTrace>();
    int stream_token{};
    auto stream = reinterpret_cast<cudaStream_t>(&stream_token);
    auto module = [stream](auto trace) {
        return std::make_unique<OutputFixture>(stream, 1, 11, 1, 2, DType::kFloat16, true, trace);
    };
    LlamaTextGenConfig config;
    config.prefill_max_length = 4;
    config.vocab_size = 16;
    config.id_eos = 9;
    config.chat_template_format = "llama3_user_header";
    config.num_layers = 1;
    auto cache = std::make_unique<LlamaKvCache>(1, 11, 2, stream, DType::kFloat16);
    auto decode = module(decode_trace);
    auto prefill = module(prefill_trace);
    const auto engines = {decode.get(), prefill.get()};
    auto tokenizer = std::make_shared<Tokenizer>();
    LlamaTextGenerationPipeline pipeline(std::move(decode), std::move(cache), config, tokenizer,
                                         std::move(prefill));
    const auto bindings = pipeline.task_bindings();
    require(bindings.size() == 1 && bindings[0].key.id == internal::ITextContinuation::kTask &&
                bindings[0].key.major == 1 && bindings[0].key.minor == 0,
            "missing continuation v1");
    auto& task = *static_cast<internal::ITextContinuation*>(bindings[0].implementation);
    const internal::ConfigEntry controls[] = {{"max_new_tokens", int64_t{2}}};
    const std::vector<int32_t> invalid{16};
    bool rejected = false;
    try {
        task.run({Span<const int32_t>{invalid.data(), invalid.size()}}, controls);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && prefill_trace->calls.empty() && decode_trace->calls.empty(),
            "out-of-vocabulary token reached the model");
    const internal::ConfigEntry chat[] = {{"use_chat_template", true},
                                          {"max_new_tokens", int64_t{2}}};
    const std::string spaces(512, ' ');
    const std::string padded = spaces + "\u3000prefix\u00a0" + spaces;
    require(task.run({std::string_view{padded}}, chat).text == "suffix",
            "discarded chat whitespace incorrectly consumed cache capacity");
    const std::string oversized(512, 'x');
    prefill_trace->calls.clear();
    bool over_capacity = false;
    try {
        task.run({std::string_view{oversized}}, chat);
    } catch (const internal::ConfigError&) {
        over_capacity = true;
    }
    require(over_capacity && prefill_trace->calls.empty(), "oversized content reached the model");
    tokenizer->max_width = 0;
    const std::string large(256 * 1024 + 1, 'x');
    try {
        (void)task.run({std::string_view{large}}, controls);
        throw std::runtime_error("unbounded tokenizer accepted an oversized prefix");
    } catch (const internal::ConfigError&) {
    }
    require(prefill_trace->calls.empty(), "unbounded tokenizer sent excessive input to prefill");
    tokenizer->max_width = 16;
    for (auto* engine : engines) {
        for (auto fault : {OutputFixture::Fault::type, OutputFixture::Fault::width,
                           OutputFixture::Fault::missing}) {
            engine->fault = fault;
            bool bad_output = false;
            try {
                task.run({std::string_view{"prefix"}}, controls);
            } catch (const std::runtime_error& error) {
                bad_output =
                    std::string_view(error.what()).find("FP32 logits") != std::string_view::npos;
            }
            require(bad_output, "malformed engine output was accepted");
        }
        engine->fault = OutputFixture::Fault::none;
    }
    const std::vector<int32_t> ids{10, 11, 12, 13, 14};
    for (const auto& source : {internal::TextSource{std::string_view("prefix")},
                               internal::TextSource{Span<const int32_t>{ids.data(), ids.size()}}}) {
        prefill_trace->calls.clear();
        decode_trace->calls.clear();
        const auto result = task.run({source}, controls);
        require(result.text == "suffix" && result.token_ids == std::vector<int32_t>({4, 5}),
                "incorrect continuation");
        require(prefill_trace->calls.size() == 2 &&
                    prefill_trace->calls[0].tokens == std::vector<int32_t>({10, 11, 12, 13}) &&
                    prefill_trace->calls[1].tokens == std::vector<int32_t>{14} &&
                    decode_trace->calls.size() == 1,
                "chunked prefill or decode did not receive the expected inputs");
    }
}
} // namespace

int main() {
    try {
        check_continuation();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
