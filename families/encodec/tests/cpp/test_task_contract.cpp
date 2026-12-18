/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/encodec/runtime/pipeline.h"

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
class Module final : public ITrtModule {
  public:
    explicit Module(bool encoder) : encoder_(encoder) {}
    int calls{};
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (encoder_) {
            const auto& x = inputs.at("input_values");
            check(x.shape == std::vector<int64_t>{1, 1, 6400, 1} && x.dtype == DType::kFloat32,
                  "wrong fixed waveform shape");
            const auto* values = static_cast<const float*>(x.data);
            check(values[0] == 0.25F && values[6399] == -0.5F &&
                      std::all_of(values + 1, values + 6399, [](float v) { return v == 0.F; }),
                  "incorrect fixed waveform input");
            for (int i = 0; i < 40; ++i)
                codes_[i] = i + 10;
            return {{"audio_codes", {codes_.data(), {1, 2, 20}, DType::kInt32}}};
        }
        const auto& codes = inputs.at("audio_codes");
        check(codes.shape == std::vector<int64_t>{1, 2, 20} && codes.dtype == DType::kInt32,
              "wrong codebook dimensions");
        const auto* values = static_cast<const int32_t*>(codes.data);
        for (int i = 0; i < 40; ++i)
            check(values[i] == 10 + i, "codebook-major ordering changed");
        pcm_.fill(0.125F);
        pcm_[6399] = -0.75F;
        return {{"audio_values", {pcm_.data(), {1, 6400}, DType::kFloat32}}};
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
    bool encoder_;
    std::array<int32_t, 40> codes_{};
    std::array<float, 6400> pcm_{};
};
template <typename Fn>
void rejects(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid EnCodec request was accepted");
}
} // namespace
int main() {
    try {
        auto e = std::make_unique<Module>(true), d = std::make_unique<Module>(false);
        const auto* enc = e.get();
        const auto* dec = d.get();
        encodec::Config cfg;
        cfg.codec_id = "facebook/encodec_24khz@c1dbe2ae3f1de713481a3b3e7c47f357092ee040/1500bps";
        encodec::Pipeline pipeline(std::move(e), std::move(d), cfg);
        auto tasks = pipeline.task_bindings();
        check(tasks.size() == 2 && tasks[0].key.id == internal::IAudioToCodecTokens::kTask &&
                  tasks[1].key.id == internal::ICodecTokensToAudio::kTask,
              "wrong EnCodec Task declarations");
        auto& encoder = *static_cast<internal::IAudioToCodecTokens*>(tasks[0].implementation);
        auto& decoder = *static_cast<internal::ICodecTokensToAudio*>(tasks[1].implementation);
        std::vector<float> mono(6400);
        mono[0] = 0.25F;
        mono[6399] = -0.5F;
        internal::AudioToCodecTokensRequest source{{{mono.data(), mono.size()}, 24000, 1}};
        auto packet = encoder.run(source, {});
        check(packet.audio_frames == 6400 && packet.channels == 1 && packet.sample_rate == 24000 &&
                  packet.codebooks == 2 && packet.frames == 20 && packet.codec_id == cfg.codec_id &&
                  packet.tokens.size() == 40,
              "wrong packet metadata");
        internal::CodecTokensToAudioRequest request{
            {{{packet.tokens.data(), packet.tokens.size()}, packet.codebooks, packet.frames},
             packet.audio_frames,
             packet.sample_rate,
             packet.channels,
             packet.codec_id}};
        auto audio = decoder.run(request, {});
        check(audio.samples.size() == 6400 && audio.samples[0] == 0.125F &&
                  audio.samples[6399] == -0.75F && audio.sample_rate == 24000 &&
                  audio.channels == 1,
              "incorrect PCM length or format");
        auto wrong_source = source;
        wrong_source.audio.sample_rate = 16000;
        rejects([&] { (void)encoder.run(wrong_source, {}); });
        const internal::ConfigEntry invalid_books{"num_codebooks",
                                                  std::int64_t{2} + (std::int64_t{1} << 32)};
        rejects([&] { (void)encoder.run(source, {&invalid_books, 1}); });
        mono[0] = std::numeric_limits<float>::infinity();
        rejects([&] { (void)encoder.run(source, {}); });
        mono[0] = 0.25F;
        auto truncated = source;
        truncated.audio.samples = {mono.data(), mono.size() - 1};
        rejects([&] { (void)encoder.run(truncated, {}); });
        auto bad = request;
        bad.packet.audio_frames = 6399;
        rejects([&] { (void)decoder.run(bad, {}); });
        bad = request;
        bad.packet.codec_id = "different";
        rejects([&] { (void)decoder.run(bad, {}); });
        bad = request;
        bad.packet.codes.frames = UINT64_MAX;
        rejects([&] { (void)decoder.run(bad, {}); });
        packet.tokens[0] = 1024;
        rejects([&] { (void)decoder.run(request, {}); });
        packet.tokens[0] = 10;
        check(enc->calls == 1 && dec->calls == 1, "invalid request reached an engine");
        check(encoder.run(source, {}).tokens == packet.tokens &&
                  decoder.run(request, {}).samples == audio.samples,
              "same-model recovery failed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
