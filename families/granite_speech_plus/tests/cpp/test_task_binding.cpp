/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite_speech_plus/runtime/pipeline.h"

#include <array>
#include <stdexcept>

namespace {
class Engine final : public trtmc::ITrtModule {
  public:
    explicit Engine(bool encoder) : audio_encoder(encoder) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        if (audio_encoder) {
            if (inputs.at("input_features").shape != tensor_shape("input_features"))
                throw std::runtime_error("unexpected audio feature shape");
            return {{"audio_features",
                     {features.data(), tensor_shape("audio_features"), trtmc::DType::kFloat32}}};
        }
        if (inputs.at("audio_features").shape != tensor_shape("audio_features"))
            throw std::runtime_error("wrong audio embedding layout");
        const auto last = *static_cast<const int32_t*>(inputs.at("last_index").data);
        logits = last == 41 ? std::array<float, 4>{0, 1, 0, 0} : std::array<float, 4>{0, 0, 1, 0};
        return {{"logits", {logits.data(), tensor_shape("logits"), trtmc::DType::kFloat32}}};
    }
    int calls{0};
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
        return name == "input_ids" || name == "input_features" || name == "audio_indices" ||
               name == "audio_features" || name == "last_index";
    }
    bool has_output(const std::string& name) const override {
        return name == "audio_features" || name == "logits";
    }
    trtmc::DType tensor_dtype(const std::string& n) const override {
        return n == "last_index" || n == "input_ids" || n == "audio_indices"
                   ? trtmc::DType::kInt32
                   : trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        if (n == "input_features")
            return {1, 208, 160};
        if (n == "audio_features")
            return audio_encoder ? std::vector<int64_t>{1, 42, 1} : std::vector<int64_t>{42, 1};
        if (n == "logits")
            return {1, 1, 4};
        if (n == "last_index")
            return {1};
        return {1, 256};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool audio_encoder;
    std::array<float, 42> features{};
    std::array<float, 4> logits{};
};
} // namespace

int main() {
    using namespace trtmc::internal;
    namespace granite = trtmc::granite_speech_plus;
    granite::Config config;
    config.vocab_size = 4;
    config.hidden_size = 1;
    config.audio_token_id = 3;
    config.eos_token_id = 2;
    config.tokens = {{}, {'A'}, {}, {}};
    config.prompt_ids.assign(42, 3);
    config.mel.window.assign(400, 1.0F);
    config.mel.filters.assign(80 * 257, 0.1F);
    auto audio = std::make_unique<Engine>(true);
    auto* encoder = audio.get();
    granite::Pipeline model(std::move(audio), std::make_unique<Engine>(false), std::move(config));
    const auto bindings = model.task_bindings();
    if (bindings.size() != 1 || bindings[0].key.id != ISpeechTranscription::kTask ||
        bindings[0].key.major != 1 || bindings[0].key.minor != 0 ||
        bindings[0].implementation != static_cast<ISpeechTranscription*>(&model))
        return 1;
    auto* task = static_cast<ISpeechTranscription*>(bindings[0].implementation);
    std::vector<float> samples(66560);
    const SpeechTranscriptionRequest request{{{samples.data(), samples.size()}, std::nullopt, 1},
                                             std::nullopt};
    auto invalid = request;
    invalid.source_language = "de";
    try {
        (void)task->run(invalid, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    std::vector<float> storage(samples.size() + 1);
    const auto* bytes = reinterpret_cast<const unsigned char*>(storage.data());
    invalid = request;
    invalid.audio.samples = {reinterpret_cast<const float*>(bytes + 1), samples.size()};
    try {
        (void)task->run(invalid, {});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    if (encoder->calls != 0)
        return 1;
    const auto transcript = task->run(request, {});
    if (transcript.text != "A" || transcript.token_ids != std::vector<int32_t>{1, 2})
        return 1;
    const ConfigEntry one[] = {{"max_output_tokens", std::int64_t{1}}};
    return task->run(request, one).token_ids == std::vector<int32_t>{1} ? 0 : 1;
}
