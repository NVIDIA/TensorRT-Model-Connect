/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vibevoice_acoustic_tokenizer/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using trtmc::DType;
using trtmc::ProfileShapeSelector;
using trtmc::TensorInfo;
using trtmc::TensorMap;
using trtmc::internal::AudioToAudioRequest;
using trtmc::vibevoice_acoustic_tokenizer::Pipeline;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Exception, typename Function>
void require_throws(Function&& function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

enum class Stage { Encode, Decode };

// Run both stages on the CPU while preserving each engine's I/O contract.
class EchoModule final : public trtmc::ITrtModule {
  public:
    EchoModule(Stage stage, std::vector<float>& waveform)
        : optimum(stage == Stage::Encode ? 32000 : 10),
          output_maximum(stage == Stage::Encode ? 70 : 224000), stage_(stage), waveform_(waveform) {
    }

    TensorMap forward(const TensorMap& inputs) override {
        ++forward_calls;
        const auto& input = inputs.at(input_name());
        require(inputs.size() == 1 && input.dtype == DType::kFloat32,
                "each stage must receive a single FP32 tensor");
        const auto channels = stage_ == Stage::Encode ? 1 : 64;
        require(input.shape.size() == 4 && input.shape[0] == 1 && input.shape[1] == channels &&
                    input.shape[2] == 1,
                "each stage must receive the expected tensor shape");
        const auto* data = static_cast<const float*>(input.data);
        input_length = input.shape.back();
        std::vector<std::int64_t> output_shape;
        if (stage_ == Stage::Encode) {
            require(input_length % 3200 == 0, "encoder waveform must align with the hop");
            waveform_.assign(data, data + input.numel());
            output_shape = {1, 64, 1, input_length / 3200};
            output_.assign(64 * (input_length / 3200), 0.375F);
            output_.back() = -0.5F;
        } else {
            require(input_length * 3200 == static_cast<std::int64_t>(waveform_.size()),
                    "decoder must receive one latent frame per encoder hop");
            require(std::all_of(data, data + input.numel() - 1,
                                [](float sample) { return sample == 0.375F; }) &&
                        data[input.numel() - 1] == -0.5F,
                    "decoder must receive the encoder's complete latent tensor");
            output_shape = {1, 1, 1, input_length * 3200};
            output_ = waveform_;
        }
        if (short_output)
            --output_shape.back();
        if (nonfinite_output)
            output_.front() = std::numeric_limits<float>::quiet_NaN();
        return {{output_name(), {output_.data(), std::move(output_shape), returned_dtype}}};
    }

    std::vector<TensorInfo> input_info() const override {
        return {{input_name(), input_profile_shape(input_name(), 0, ProfileShapeSelector::kOpt),
                 DType::kFloat32, true}};
    }
    std::vector<TensorInfo> output_info() const override {
        return {{output_name(),
                 {1, stage_ == Stage::Encode ? 64 : 1, 1, output_maximum},
                 DType::kFloat32,
                 false}};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string& name, std::int32_t profile,
                                                  ProfileShapeSelector selector) const override {
        if (name != input_name() || profile != 0)
            return {};
        const bool encode = stage_ == Stage::Encode;
        const auto channels = encode ? 1 : 64;
        switch (selector) {
        case ProfileShapeSelector::kMin:
            return {1, channels, 1, encode ? 3200 : 1};
        case ProfileShapeSelector::kOpt:
            return {1, channels, 1, optimum};
        case ProfileShapeSelector::kMax:
            return {1, channels, 1, encode ? 224000 : 70};
        }
        return {};
    }

    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override {
        throw std::logic_error("expected host waveform execution");
    }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {
        throw std::logic_error("expected host waveform execution");
    }
    void forward_async(const TensorMap&) override {
        throw std::logic_error("expected synchronous waveform execution");
    }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::int32_t optimization_profile_count() const override { return 1; }
    bool has_input(const std::string& name) const override { return name == input_name(); }
    bool has_output(const std::string& name) const override { return name == output_name(); }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        return has_input(name) ? input_info().front().shape : output_info().front().shape;
    }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string& name) const override { return has_input(name); }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int forward_calls{0};
    std::int64_t input_length{0};
    std::int64_t optimum;
    std::int64_t output_maximum;
    bool short_output{false};
    bool nonfinite_output{false};
    DType returned_dtype{DType::kFloat32};

  private:
    const char* input_name() const { return stage_ == Stage::Encode ? "input_values" : "latents"; }
    const char* output_name() const { return stage_ == Stage::Encode ? "latents" : "audio"; }

    Stage stage_;
    std::vector<float>& waveform_;
    std::vector<float> output_;
};

struct Fixture {
    std::vector<float> waveform;
    EchoModule* encoder{nullptr};
    EchoModule* decoder{nullptr};
    Pipeline pipeline{make_module(Stage::Encode, encoder), make_module(Stage::Decode, decoder)};

  private:
    std::unique_ptr<EchoModule> make_module(Stage stage, EchoModule*& pointer) {
        auto module = std::make_unique<EchoModule>(stage, waveform);
        pointer = module.get();
        return module;
    }
};

AudioToAudioRequest request(const std::vector<float>& samples,
                            std::optional<std::uint32_t> sample_rate = 24000,
                            std::uint32_t channels = 1) {
    return {{{samples.data(), samples.size()}, sample_rate, channels}};
}

void test_normalizes_before_padding_and_crops() {
    Fixture fixture;
    auto& pipeline = fixture.pipeline;

    const auto result = pipeline.run(request({1.0F, -1.0F}), {});
    require(fixture.waveform.size() == 3200, "short input must be padded to one frame");
    require(std::all_of(fixture.waveform.begin() + 2, fixture.waveform.end(),
                        [](float sample) { return sample == 0.0F; }),
            "right padding must be zero");
    require(result.samples.size() == 2 && result.sample_rate == 24000 && result.channels == 1,
            "output must be cropped to the input length with mono 24 kHz metadata");
    require(std::abs(result.samples[0] - 0.056234076F) < 1e-8F &&
                std::abs(result.samples[1] + 0.056234076F) < 1e-8F,
            "RMS normalization must use the original signal and preserve its polarity");

    pipeline.run(request(std::vector<float>(3200)), {});
    require(fixture.waveform.size() == 3200, "aligned input must not get an extra frame");
    pipeline.run(request(std::vector<float>(224000)), {});
    require(fixture.encoder->input_length == 224000 && fixture.decoder->input_length == 70,
            "maximum length must fit both profiles");
}

void test_limits_only_when_peak_exceeds_one() {
    Fixture fixture;
    auto& pipeline = fixture.pipeline;
    auto samples = std::vector<float>(3201);
    samples.back() = -1.0F;

    const auto result = pipeline.run(request(samples), {});
    require(fixture.encoder->input_length == 6400 && fixture.decoder->input_length == 2 &&
                result.samples.size() == 3201,
            "unaligned audio above one frame must round up and crop back");
    require(std::abs(result.samples.back() + 0.999999686F) < 1e-7F,
            "peaks above one must be divided by peak plus epsilon");
}

void test_normalization_stays_finite_at_extreme_pcm_values() {
    Fixture fixture;
    auto& pipeline = fixture.pipeline;
    const auto loud = pipeline.run(request(std::vector<float>(3200, 1e18F)), {});
    require(std::abs(loud.samples.front() - 0.0562341325F) < 1e-8F,
            "RMS accumulation must stay finite when only the sum overflows FP32");

    const float maximum = std::numeric_limits<float>::max();
    const auto extreme = pipeline.run(request({maximum, -maximum}), {});
    require(std::abs(extreme.samples[0] - 0.0562341325F) < 1e-8F &&
                std::abs(extreme.samples[1] + 0.0562341325F) < 1e-8F,
            "RMS accumulation must handle the largest finite FP32 samples");

    const auto quiet = pipeline.run(request({1e-30F}), {});
    require(std::abs(quiet.samples[0] - 5.62341325e-26F) < 1e-32F,
            "epsilon must preserve a small, nonzero PCM amplitude");
    const auto silence = pipeline.run(request({0.0F}), {});
    require(silence.samples == std::vector<float>{0.0F}, "silence must remain silence");
}

void test_rejects_invalid_input() {
    Fixture fixture;
    auto& pipeline = fixture.pipeline;
    require_throws<std::invalid_argument>([&] { pipeline.run(request({}), {}); },
                                          "empty input must be rejected");
    require_throws<std::invalid_argument>([&] { pipeline.run(request({1.0F}, {}), {}); },
                                          "missing sample rate must be rejected");
    require_throws<std::invalid_argument>([&] { pipeline.run(request({1.0F}, 16000), {}); },
                                          "non-24 kHz input must be rejected");
    require_throws<std::invalid_argument>(
        [&] { pipeline.run(request({0.0F, 0.0F}, 24000, 2), {}); },
        "stereo input must be rejected");
    require_throws<std::invalid_argument>(
        [&] { pipeline.run(request({std::numeric_limits<float>::infinity()}), {}); },
        "nonfinite input must be rejected");
    require_throws<std::invalid_argument>(
        [&] { pipeline.run(request(std::vector<float>(224001)), {}); },
        "input longer than the engine profile must be rejected");
    require(fixture.waveform.empty(), "invalid requests must never reach the engine");
}

void test_rejects_incompatible_engine() {
    std::vector<float> waveform;
    for (const auto stage : {Stage::Encode, Stage::Decode}) {
        const auto build = [&](bool bad_profile) {
            auto encoder = std::make_unique<EchoModule>(Stage::Encode, waveform);
            auto decoder = std::make_unique<EchoModule>(Stage::Decode, waveform);
            auto& engine = stage == Stage::Encode ? *encoder : *decoder;
            if (bad_profile)
                ++engine.optimum;
            else
                --engine.output_maximum;
            Pipeline pipeline(std::move(encoder), std::move(decoder));
        };
        require_throws<std::runtime_error>([&] { build(true); },
                                           "both optimization profiles must be checked");
        require_throws<std::runtime_error>([&] { build(false); },
                                           "both output shapes must be checked at load");
    }
}

void test_rejects_invalid_output() {
    for (const auto stage : {Stage::Encode, Stage::Decode}) {
        Fixture fixture;
        auto& engine = stage == Stage::Encode ? *fixture.encoder : *fixture.decoder;
        const auto run = [&] { fixture.pipeline.run(request({1.0F}), {}); };

        engine.short_output = true;
        require_throws<std::runtime_error>(run, "unexpected output shape must be rejected");
        engine.short_output = false;
        engine.returned_dtype = DType::kFloat16;
        require_throws<std::runtime_error>(run, "unexpected output dtype must be rejected");
        engine.returned_dtype = DType::kFloat32;
        engine.nonfinite_output = true;
        require_throws<std::runtime_error>(run, "nonfinite output must be rejected");
        if (stage == Stage::Encode)
            require(fixture.decoder->forward_calls == 0,
                    "invalid encoder outputs must never reach the decoder");
    }
}

} // namespace

int main() {
    try {
        test_normalizes_before_padding_and_crops();
        test_limits_only_when_peak_exceeds_one();
        test_normalization_stays_finite_at_extreme_pcm_values();
        test_rejects_invalid_input();
        test_rejects_incompatible_engine();
        test_rejects_invalid_output();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
