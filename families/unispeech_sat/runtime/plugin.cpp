/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::unispeech_sat {
namespace {

struct Profile {
    std::uint32_t rate;
    std::size_t min_samples;
    std::size_t max_samples;
    std::int64_t dim;
    std::string embedding_space;
};

class Pipeline final : public internal::IModel, public internal::IAudioToSpeakerEmbedding {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Profile profile)
        : engine_(std::move(engine)), profile_(std::move(profile)) {
        if (!engine_ || !engine_->ok() || profile_.rate != 16000 || profile_.min_samples < 5200 ||
            profile_.max_samples < profile_.min_samples || profile_.max_samples > 160000 ||
            profile_.dim != 512 || profile_.embedding_space.empty()) {
            throw std::runtime_error("Invalid UniSpeech-SAT bundle profile");
        }
    }

    const char* task() const noexcept override {
        return internal::IAudioToSpeakerEmbedding::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IAudioToSpeakerEmbedding>(*this)};
    }

    internal::SemanticEmbeddingResult run(const internal::AudioToSpeakerEmbeddingRequest& request,
                                          internal::ConfigView config) override {
        internal::validate_config({}, config);
        const auto& input = request.audio;
        const auto samples = input.samples;
        if (input.channels != 1 || input.sample_rate.value_or(profile_.rate) != profile_.rate ||
            samples.size() < profile_.min_samples || samples.size() > profile_.max_samples) {
            throw std::invalid_argument(
                "UniSpeech-SAT requires one in-profile mono 16 kHz utterance");
        }
        if (!samples.data() || !std::all_of(samples.begin(), samples.end(), [](float value) {
                return std::isfinite(value) && value >= -1.0F && value <= 1.0F;
            })) {
            throw std::invalid_argument("UniSpeech-SAT requires finite PCM samples in [-1, 1]");
        }
        std::vector<float> waveform_samples(samples.begin(), samples.end());
        Tensor waveform{waveform_samples.data(),
                        {1, static_cast<std::int64_t>(samples.size())},
                        DType::kFloat32};
        const std::scoped_lock lock(mutex_);
        const auto outputs = engine_->forward({{"waveform", waveform}});
        const auto found = outputs.find("embedding");
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, profile_.dim}) {
            throw std::runtime_error("UniSpeech-SAT returned an invalid embedding");
        }
        const auto* values = static_cast<const float*>(found->second.data);
        if (!std::all_of(values, values + profile_.dim,
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("UniSpeech-SAT returned a nonfinite embedding");
        }
        return {{values, values + profile_.dim}, profile_.embedding_space, "statistics", "none"};
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    Profile profile_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::unispeech_sat

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using trtmc::unispeech_sat::Pipeline;
    using trtmc::unispeech_sat::Profile;
    if (context.kv_cache_size_bytes != 0 ||
        context.reader.info().task != trtmc::internal::IAudioToSpeakerEmbedding::kTask) {
        throw std::invalid_argument("Invalid UniSpeech-SAT Task or KV cache configuration");
    }
    const auto metadata = context.reader.read_section("runtime.json");
    const auto profile = nlohmann::json::parse(metadata.begin(), metadata.end());
    const auto plan = context.reader.read_section("speaker.plan");
    if (plan.empty()) {
        throw std::runtime_error("UniSpeech-SAT embedding engine is empty");
    }
    return new Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                        Profile{profile.at("sample_rate").get<std::uint32_t>(),
                                profile.at("min_samples").get<std::size_t>(),
                                profile.at("max_samples").get<std::size_t>(),
                                profile.at("embedding_dim").get<std::int64_t>(),
                                profile.at("embedding_space").get<std::string>()});
}
