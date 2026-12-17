/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dia/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace trtmc;
void check(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}
enum class Stage { Encoder, Decoder, Codec };
class Module final : public ITrtModule {
  public:
    explicit Module(Stage stage) : stage_(stage) {}
    int calls{};
    bool wrong_shape{};
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (stage_ == Stage::Encoder) {
            const auto& input = inputs.at("input_ids");
            check(input.dtype == DType::kInt32 && input.shape == std::vector<int64_t>{1, 256},
                  "bad encoder input layout");
            const auto* ids = static_cast<const int32_t*>(input.data);
            check(ids[0] == 1 && ids[1] == ' ' && ids[2] == 'A' && ids[3] == 2,
                  "speech path lost speaker marker tokens");
            values_.assign(256 * 1024, 0.F);
            return {{"encoder_hidden", {values_.data(), {1, 256, 1024}, DType::kFloat32}}};
        }
        if (stage_ == Stage::Decoder) {
            const auto& prefix = inputs.at("audio_ids");
            check(prefix.shape == std::vector<int64_t>{1, 160, 9} && prefix.dtype == DType::kInt32,
                  "bad decoder prefix");
            values_.assign(9 * 1028, 0.F);
            for (int channel = 0; channel < 9; ++channel)
                values_[channel * 1028 + channel + 1] = 1.F;
            return {{"logits", {values_.data(), {1, 9, 1028}, DType::kFloat32}}};
        }
        const auto& codes = inputs.at("audio_codes");
        check(codes.shape == std::vector<int64_t>{1, 9, 1} && codes.dtype == DType::kInt32,
              "17 decoding steps should produce one complete nine-channel frame");
        const auto* values = static_cast<const int32_t*>(codes.data);
        for (int c = 0; c < 9; ++c)
            check(values[c] == c + 1, "wrong delayed codebook order");
        values_.assign(512, 0.25F);
        return {{"audio_values", {values_.data(), {1, wrong_shape ? 511 : 512}, DType::kFloat32}}};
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
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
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
    Stage stage_;
    std::vector<float> values_;
};
template <class Exception, class Fn>
void rejects(Fn fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Dia accepted an invalid request or engine output");
}
} // namespace
int main() {
    try {
        auto encoder = std::make_unique<Module>(Stage::Encoder);
        auto codec = std::make_unique<Module>(Stage::Codec);
        auto* inputs = encoder.get();
        auto* outputs = codec.get();
        dia::Pipeline pipeline(std::move(encoder), std::make_unique<Module>(Stage::Decoder),
                               std::move(codec));
        const auto tasks = pipeline.task_bindings();
        check(tasks.size() == 1 && tasks[0].key.id == internal::ITextToSpeech::kTask &&
                  tasks[0].key.major == 1 && tasks[0].key.minor == 0,
              "missing versioned Dia speech task");
        auto& task = *static_cast<internal::ITextToSpeech*>(tasks[0].implementation);
        const internal::ConfigEntry budget{"max_new_tokens", int64_t{17}},
            invalid{"max_new_tokens", int64_t{129}};
        const internal::TextToSpeechRequest text{"[S1] A[S2] B", {}};
        rejects<internal::ConfigError>([&] { (void)task.run(text, {&invalid, 1}); });
        rejects<std::invalid_argument>([&] { (void)task.run({text.text, "fr"}, {&budget, 1}); });
        rejects<std::invalid_argument>([&] { (void)task.run({"", {}}, {&budget, 1}); });
        check(inputs->calls == 0, "invalid request ran the encoder");
        const auto audio = task.run(text, {&budget, 1});
        check(audio.sample_rate == 44100 && audio.channels == 1 &&
                  audio.samples == std::vector<float>(512, 0.25F),
              "incorrect owned PCM");
        outputs->wrong_shape = true;
        rejects<std::runtime_error>([&] { (void)task.run(text, {&budget, 1}); });
        outputs->wrong_shape = false;
        check(task.run({text.text, "en"}, {&budget, 1}).samples == audio.samples,
              "valid request failed after a rejected call");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
