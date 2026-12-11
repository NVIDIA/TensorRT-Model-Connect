/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glmasr/runtime/pipeline.h"

#include <array>
#include <iostream>
#include <limits>

namespace {
class Engine final : public trtmc::ITrtModule {
  public:
    explicit Engine(bool encoder) : encoder_(encoder) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        if (encoder_) {
            if (inputs.at("mel_features").shape != std::vector<int64_t>{1, 16})
                throw std::logic_error("invalid input feature geometry");
            return {{"audio_embeddings", {values_.data(), {2, 1}, trtmc::DType::kFloat32}}};
        }
        if (inputs.at("use_input_embed").data == nullptr)
            throw std::logic_error("missing decoder embedding flag");
        return {{"logits", {values_.data(), {1, 3}, trtmc::DType::kFloat32}}};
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
    bool has_input(const std::string& name) const override { return name == "input_embed"; }
    bool has_output(const std::string&) const override { return true; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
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
    bool encoder_;
    std::array<float, 3> values_{0.0F, 1.0F, 0.0F};
};

class State final : public trtmc::GlmAsrInferenceState {
  public:
    void reset() override { pos = 0; }
    void bind_to(trtmc::ITrtModule&) override {}
    void prepare_step(trtmc::TensorMap&, int32_t) override {}
    void advance(int32_t count) override { pos += count; }
    int32_t position() const override { return pos; }
    int32_t max_length() const override { return 32; }
    int32_t num_layers() const override { return 1; }
    bool needs_attention_mask() const override { return false; }
    std::size_t device_memory_bytes() const override { return 0; }
    const char* state_type() const override { return "test"; }
    bool ok() const override { return true; }

  private:
    int32_t pos{0};
};
} // namespace

int main() {
    try {
        trtmc::GlmAsrConfig config;
        config.max_cache_length = 32;
        config.mel_num_bins = 1;
        config.mel_n_fft = 4;
        config.mel_sampling_rate = 32;
        config.mel_chunk_length = 1;
        config.mel_hop_length = 2;
        config.mel_length = 16;
        config.audio_embedding_size = 1;
        config.max_audio_embeddings = 2;
        config.vocab_size = 3;
        config.eos_token_ids = {2};
        auto encoder = std::make_unique<Engine>(true);
        auto decoder = std::make_unique<Engine>(false);
        const auto* encoder_calls = encoder.get();
        const auto* decoder_calls = decoder.get();
        trtmc::GlmAsrPipeline pipeline(std::move(encoder), std::move(decoder),
                                       std::make_unique<State>(), config, {{1, 1, 1}, 3, 1},
                                       nullptr);
        const auto bindings = pipeline.task_bindings();
        using Task = trtmc::internal::ISpeechTranscription;
        if (bindings.size() != 1 || bindings[0].key.id != Task::kTask || bindings[0].key.major != 1)
            return 1;
        auto& task = *static_cast<Task*>(bindings[0].implementation);
        std::array<float, 32> samples{};
        trtmc::internal::SpeechTranscriptionRequest request{
            {{samples.data(), samples.size()}, {}, 1}, {}};
        trtmc::internal::ConfigEntry limit{"max_output_tokens", std::int64_t{2}};
        const trtmc::internal::ConfigView options{&limit, 1};
        request.source_language = "en";
        try {
            (void)task.run(request, options);
            return 1;
        } catch (const std::invalid_argument&) {
        }
        request.source_language.reset();
        samples.front() = std::numeric_limits<float>::quiet_NaN();
        try {
            (void)task.run(request, options);
            return 1;
        } catch (const std::invalid_argument&) {
        }
        samples.front() = 0;
        const auto valid_audio = request.audio;
        // Downstream cache capacity applies after sample-rate conversion; reject
        // oversized metadata before reading the sample payload.
        request.audio = {{samples.data(), 1U << 25}, 1U, 1};
        try {
            (void)task.run(request, options);
            return 1;
        } catch (const trtmc::internal::ConfigError&) {
        }
        request.audio = valid_audio;
        if (encoder_calls->calls || decoder_calls->calls)
            return 1;
        const auto result = task.run(request, options);
        if (result.token_ids != std::vector<int32_t>{1, 1} || encoder_calls->calls != 1 ||
            decoder_calls->calls == 0)
            return 1;
        request.audio.sample_rate = 16;
        return task.run(request, options).token_ids == result.token_ids ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
