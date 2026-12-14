/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vibevoice_acoustic_tokenizer/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::vibevoice_acoustic_tokenizer {
namespace {

constexpr std::uint32_t kSampleRate = 24000;
constexpr std::size_t kHop = 3200;
constexpr std::size_t kOptSamples = 32000;
constexpr std::size_t kMaxSamples = 224000;
constexpr double kTargetDbFs = -25.0;
constexpr double kEpsilon = 1e-6;
constexpr std::int64_t kLatentChannels = 64;
constexpr char kInput[] = "input_values";
constexpr char kLatents[] = "latents";
constexpr char kOutput[] = "audio";

std::vector<std::int64_t> signal_shape(std::int64_t channels, std::size_t length) {
    return {1, channels, 1, static_cast<std::int64_t>(length)};
}

bool matches_tensor(const std::vector<TensorInfo>& tensors, const char* name) {
    return tensors.size() == 1 && tensors.front().name == name &&
           tensors.front().dtype == DType::kFloat32;
}

void require_engine(const std::unique_ptr<ITrtModule>& engine, const char* input,
                    const char* output, std::int64_t input_channels,
                    const std::array<std::size_t, 3>& input_lengths,
                    const std::vector<std::int64_t>& output_shape) {
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("vibevoice_acoustic_tokenizer failed to load ") +
                                 output + " engine");
    const auto outputs = engine->output_info();
    if (!matches_tensor(engine->input_info(), input) || !matches_tensor(outputs, output) ||
        outputs.front().shape != output_shape || !engine->input_is_dynamic(input) ||
        engine->optimization_profile_count() != 1 || engine->profile_idx() != 0)
        throw std::runtime_error(std::string("vibevoice_acoustic_tokenizer incompatible I/O for ") +
                                 output + " engine");

    using Selector = ProfileShapeSelector;
    constexpr std::array selectors{Selector::kMin, Selector::kOpt, Selector::kMax};
    for (std::size_t index = 0; index < selectors.size(); ++index) {
        if (engine->input_profile_shape(input, 0, selectors[index]) !=
            signal_shape(input_channels, input_lengths[index]))
            throw std::runtime_error(
                std::string("vibevoice_acoustic_tokenizer incompatible profile for ") + output +
                " engine");
    }
}

const Tensor& require_output(const TensorMap& outputs, const char* name,
                             const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (outputs.size() != 1 || found == outputs.end() || !found->second.data ||
        found->second.dtype != DType::kFloat32 || found->second.shape != shape)
        throw std::runtime_error(std::string("vibevoice_acoustic_tokenizer incompatible output: ") +
                                 name);

    const auto& tensor = found->second;
    const auto* data = static_cast<const float*>(tensor.data);
    if (!std::all_of(data, data + tensor.numel(),
                     [](float sample) { return std::isfinite(sample); }))
        throw std::runtime_error(std::string("vibevoice_acoustic_tokenizer nonfinite output: ") +
                                 name);
    return tensor;
}

std::vector<float> prepare_waveform(const internal::AudioView& audio) {
    const auto count = audio.samples.size();
    if (audio.sample_rate != kSampleRate || audio.channels != 1 || !audio.samples.data() ||
        count == 0 || count > kMaxSamples)
        throw std::invalid_argument(
            "vibevoice_acoustic_tokenizer requires 1 to 224000 mono samples at 24000 Hz");

    double sum_squares = 0.0;
    double peak = 0.0;
    for (double sample : audio.samples) {
        if (!std::isfinite(sample))
            throw std::invalid_argument("vibevoice_acoustic_tokenizer requires finite PCM samples");
        // Even the square of the largest finite float fits in double.
        sum_squares += sample * sample;
        peak = std::max(peak, std::abs(sample));
    }
    const double rms = std::sqrt(sum_squares / static_cast<double>(count));
    double scale = std::pow(10.0, kTargetDbFs / 20.0) / (rms + kEpsilon);
    const double normalized_peak = peak * scale;
    if (normalized_peak > 1.0)
        scale /= normalized_peak + kEpsilon;

    std::vector<float> waveform(((count + kHop - 1) / kHop) * kHop, 0.0F);
    std::transform(audio.samples.begin(), audio.samples.end(), waveform.begin(),
                   [scale](float sample) { return static_cast<float>(sample * scale); });
    return waveform;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)) {
    require_engine(encoder_, kInput, kLatents, 1, {kHop, kOptSamples, kMaxSamples},
                   signal_shape(kLatentChannels, kMaxSamples / kHop));
    require_engine(decoder_, kLatents, kOutput, kLatentChannels,
                   {1, kOptSamples / kHop, kMaxSamples / kHop}, signal_shape(1, kMaxSamples));
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IAudioToAudio>(*this)};
}

internal::AudioResult Pipeline::run(const internal::AudioToAudioRequest& request,
                                    internal::ConfigView) {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    auto waveform = prepare_waveform(request.audio);
    const auto audio_shape = signal_shape(1, waveform.size());
    const auto latent_shape = signal_shape(kLatentChannels, waveform.size() / kHop);
    const auto inference_start = Clock::now();
    const auto encoded =
        encoder_->forward({{kInput, {waveform.data(), audio_shape, DType::kFloat32}}});
    const auto& latents = require_output(encoded, kLatents, latent_shape);
    // The encoder owns its host output buffer and is not run again during decoding.
    const auto decoded = decoder_->forward({{kLatents, latents}});
    const auto inference_end = Clock::now();
    const auto& audio = require_output(decoded, kOutput, audio_shape);
    const auto* samples = static_cast<const float*>(audio.data);

    internal::AudioResult result;
    result.samples.assign(samples, samples + request.audio.samples.size());
    result.sample_rate = kSampleRate;
    result.channels = 1;
    result.setup_ms = Milliseconds(inference_start - start).count();
    result.inference_ms = Milliseconds(inference_end - inference_start).count();
    return result;
}

} // namespace trtmc::vibevoice_acoustic_tokenizer
