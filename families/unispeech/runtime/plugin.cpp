/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace trtmc::unispeech {
namespace {

constexpr int kSampleRate = 16000;
constexpr int kFeatureWidth = 1024;
constexpr std::size_t kReceptiveField = 400;
constexpr std::size_t kHopLength = 320;
constexpr std::size_t kMaxSamples = 32000;

class Pipeline final : public IAudioFeatureExtractor {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("UniSpeech requires a loaded feature engine");
    }

    std::size_t max_input_samples() const noexcept override { return kMaxSamples; }

    AudioFeatureResult extract(const AudioFeatureRequest& request) override {
        const auto count = request.samples.size();
        if (!request.samples.data() || count < kReceptiveField || count > kMaxSamples ||
            request.channels != 1 || request.sample_rate != kSampleRate) {
            throw std::invalid_argument(
                "UniSpeech requires 400 to 32000 mono PCM samples at 16000 Hz");
        }
        const auto samples = request.samples;
        if (!std::all_of(samples.begin(), samples.end(),
                         [](float x) { return std::isfinite(x) && x >= -1.0F && x <= 1.0F; })) {
            throw std::invalid_argument("UniSpeech requires finite PCM samples in [-1, 1]");
        }

        const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / count;
        const double squared =
            std::accumulate(samples.begin(), samples.end(), 0.0, [mean](double sum, float x) {
                const auto centered = x - mean;
                return sum + centered * centered;
            });
        const double deviation = std::sqrt(squared / count + 1e-7);
        std::vector<float> normalized(count);
        std::transform(samples.begin(), samples.end(), normalized.begin(),
                       [=](float x) { return static_cast<float>((x - mean) / deviation); });

        const auto frames = static_cast<std::int64_t>((count - kReceptiveField) / kHopLength + 1);
        Tensor input{
            normalized.data(), {1, 1, 1, static_cast<std::int64_t>(count)}, DType::kFloat32};
        const std::scoped_lock lock(mutex_);
        const auto outputs = engine_->forward({{"waveform", input}});
        const auto found = outputs.find("features");
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{frames, kFeatureWidth}) {
            throw std::runtime_error("UniSpeech engine returned invalid frame features");
        }
        const auto* values = static_cast<const float*>(found->second.data);
        if (!std::all_of(values, values + frames * kFeatureWidth,
                         [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("UniSpeech engine returned nonfinite features");
        }

        AudioFeatureResult result;
        result.features.assign(values, values + frames * kFeatureWidth);
        result.frames = frames;
        result.dim = kFeatureWidth;
        result.sample_rate = kSampleRate;
        result.hop_length = kHopLength;
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::unispeech

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("unispeech does not support --kv-cache-size");
    if (context.reader.info().task != "audio_features") {
        throw std::invalid_argument("UniSpeech requires an audio_features bundle");
    }
    const auto plan = context.reader.read_section("features.plan");
    if (plan.empty())
        throw std::runtime_error("UniSpeech feature engine is empty");
    return new trtmc::unispeech::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
