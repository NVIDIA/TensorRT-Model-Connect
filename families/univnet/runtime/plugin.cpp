/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

namespace trtmc::univnet {
namespace {

constexpr std::int64_t kMelBins = 100;
constexpr std::int64_t kNoiseChannels = 64;
constexpr std::int64_t kHop = 256;
constexpr std::uint32_t kSampleRate = 24000;
const std::array<internal::ConfigField, 1> kConfig{{
    {"seed", internal::ConfigKind::I64, std::nullopt,
     "Optional unsigned 32-bit Gaussian noise seed"},
}};

std::uint32_t noise_seed(internal::ConfigView config) {
    internal::validate_config({kConfig.data(), kConfig.size()}, config);
    const auto seed =
        internal::config_get<std::int64_t>(config, {kConfig.data(), kConfig.size()}, "seed");
    if (!seed)
        return std::random_device{}();
    if (*seed < 0 || *seed > std::numeric_limits<std::uint32_t>::max())
        throw internal::ConfigError("UnivNet seed must be in [0, 4294967295]");
    return static_cast<std::uint32_t>(*seed);
}

std::vector<float> gaussian_noise(std::int64_t frames, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::vector<float> noise(static_cast<std::size_t>(frames * kNoiseChannels));
    constexpr double kScale = 1.0 / 4294967296.0;
    constexpr double kTau = 6.28318530717958647692;
    auto uniform = [&]() { return (static_cast<double>(random()) + 0.5) * kScale; };
    // Map raw MT19937 words explicitly so seeded parity is independent of the
    // standard library's normal_distribution implementation.
    for (std::size_t i = 0; i < noise.size(); i += 2) {
        const double radius = std::sqrt(-2.0 * std::log(uniform()));
        const double angle = kTau * uniform();
        noise[i] = static_cast<float>(radius * std::cos(angle));
        noise[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
    return noise;
}

class Pipeline final : public internal::IModel, public internal::ISpectrogramToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::int64_t frames)
        : engine_(std::move(engine)), frames_(frames) {}

    const char* task() const noexcept override { return "spectrogram_to_audio"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {
            internal::bind<internal::ISpectrogramToAudio>(*this, {kConfig.data(), kConfig.size()})};
    }

    internal::AudioResult run(const internal::SpectrogramToAudioRequest& request,
                              internal::ConfigView config) override {
        const auto& mel = request.spectrogram;
        if (mel.rows != static_cast<std::uint64_t>(frames_) || mel.columns != kMelBins ||
            mel.values.size() != static_cast<std::size_t>(frames_ * kMelBins) || !mel.values.data())
            throw std::invalid_argument("UnivNet spectrogram differs from the built frame profile");
        for (const float value : mel.values)
            if (!std::isfinite(value))
                throw std::invalid_argument("UnivNet spectrogram must contain finite values");
        auto noise = gaussian_noise(frames_, noise_seed(config));
        const TensorMap input{
            {"spectrogram", {const_cast<float*>(mel.values.data()), {frames_, kMelBins}}},
            {"noise", {noise.data(), {frames_, kNoiseChannels}}},
        };
        const std::lock_guard<std::mutex> lock(engine_mutex_);
        const auto output = engine_->forward(input);
        const auto wave = output.find("waveform");
        const auto samples = frames_ * kHop;
        if (wave == output.end() || wave->second.dtype != DType::kFloat32 ||
            wave->second.shape != std::vector<std::int64_t>{samples} || !wave->second.data)
            throw std::runtime_error("Invalid UnivNet waveform shape or type");
        const auto* pcm = static_cast<const float*>(wave->second.data);
        if (!std::all_of(pcm, pcm + samples,
                         [](float v) { return std::isfinite(v) && v >= -1.f && v <= 1.f; }))
            throw std::runtime_error("UnivNet returned a sample outside the waveform range");

        internal::AudioResult result;
        result.samples.assign(pcm, pcm + samples);
        result.sample_rate = kSampleRate;
        result.channels = 1;
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::int64_t frames_;
    std::mutex engine_mutex_;
};

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0)
        throw std::runtime_error(std::string("UnivNet bundle lacks ") + name);
    return reader.read_section(name);
}

void validate_engine(const ITrtModule& engine, std::int64_t frames) {
    if (engine.input_info().size() != 2 || engine.output_info().size() != 1)
        throw std::runtime_error("Invalid UnivNet engine binding count");
    if (!engine.has_input("spectrogram") || !engine.has_input("noise") ||
        !engine.has_output("waveform") ||
        engine.tensor_shape("spectrogram") != std::vector<std::int64_t>{frames, kMelBins} ||
        engine.tensor_shape("noise") != std::vector<std::int64_t>{frames, kNoiseChannels} ||
        engine.tensor_shape("waveform") != std::vector<std::int64_t>{frames * kHop} ||
        engine.tensor_dtype("spectrogram") != DType::kFloat32 ||
        engine.tensor_dtype("noise") != DType::kFloat32 ||
        engine.tensor_dtype("waveform") != DType::kFloat32)
        throw std::runtime_error("UnivNet engine bindings differ from the FP32 frame profile");
}

std::int64_t read_frames(const BundleReader& reader) {
    const auto* metadata = reader.find_section("runtime.json");
    if (!metadata || metadata->length > 32)
        throw std::runtime_error("Invalid UnivNet runtime metadata size");
    const auto raw = section(reader, "runtime.json");
    if (std::find(raw.begin(), raw.end(), '\0') != raw.end())
        throw std::runtime_error("Invalid UnivNet runtime metadata");
    const auto frames = nlohmann::json::parse(raw.begin(), raw.end());
    if (!frames.is_number_unsigned() || frames.get<std::uint64_t>() < 4 ||
        frames.get<std::uint64_t>() > 1024)
        throw std::runtime_error("Invalid UnivNet frame profile");
    return frames.get<std::int64_t>();
}

} // namespace
} // namespace trtmc::univnet

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::univnet;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("univnet does not support --kv-cache-size");
    if (context.reader.info().task != "spectrogram_to_audio")
        throw std::invalid_argument("UnivNet requires spectrogram_to_audio");
    const auto frames = read_frames(context.reader);
    const auto plan = section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("UnivNet engine failed to load");
    validate_engine(*engine, frames);
    return new Pipeline(std::move(engine), frames);
}
