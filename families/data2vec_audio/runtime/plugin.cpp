/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/data2vec_audio/runtime/ctc.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <utility>

namespace trtmc::data2vec_audio {
namespace {

constexpr std::uint32_t kSampleRate = 16000;
constexpr std::int64_t kMinSamples = 400;
constexpr std::int64_t kMaxSamples = 480000;
constexpr std::int64_t kVocabSize = 32;
constexpr std::uint32_t kMaxChannels = 256;
const std::vector<std::int32_t> kKernels{10, 3, 3, 3, 3, 2, 2};
const std::vector<std::int32_t> kStrides{5, 2, 2, 2, 2, 2, 2};

struct RuntimeConfig {
    std::int64_t max_samples;
    CtcVocabulary vocabulary;
};

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* info = bundle.find_section(name);
    if (info == nullptr || info->length == 0)
        throw std::runtime_error(std::string("data2vec_audio is missing section ") + name);
    return bundle.read_section(name);
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::runtime_error("data2vec_audio runtime.json contains a NUL byte");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    const auto& max_samples = json.at("max_samples");
    if (!max_samples.is_number_unsigned() || max_samples.get<std::uint64_t>() < kMinSamples ||
        max_samples.get<std::uint64_t>() > kMaxSamples) {
        throw std::runtime_error("data2vec_audio runtime.json has an invalid maximum sample count");
    }
    if (!json.at("tokens").is_array() || json.at("tokens").size() != kVocabSize)
        throw std::runtime_error("data2vec_audio runtime.json must carry 32 vocabulary tokens");
    auto tokens = json.at("tokens").get<std::vector<std::string>>();
    const std::set<std::string> distinct(tokens.begin(), tokens.end());
    if (distinct.size() != tokens.size() || tokens.front() != "<pad>" || distinct.count("|") == 0)
        throw std::runtime_error("data2vec_audio runtime.json has an invalid CTC vocabulary");
    for (const auto& token : tokens) {
        if (token.empty() || !std::all_of(token.begin(), token.end(), [](unsigned char byte) {
                return byte >= 0x20 && byte <= 0x7e;
            })) {
            throw std::runtime_error("data2vec_audio runtime.json has a non-ASCII CTC token");
        }
    }
    return {max_samples.get<std::int64_t>(), {std::move(tokens), 0, "|"}};
}

void validate_engine(const ITrtModule& engine, const RuntimeConfig& config) {
    const auto inputs = engine.input_info();
    const auto outputs = engine.output_info();
    const auto max_frames = feature_frames(config.max_samples, kKernels, kStrides);
    if (inputs.size() != 1 || inputs.front().name != "audio" ||
        inputs.front().dtype != DType::kFloat32 ||
        inputs.front().shape !=
            std::vector<std::int64_t>{1, 1, 1, std::min<std::int64_t>(80000, config.max_samples)} ||
        outputs.size() != 1 || outputs.front().name != "logits" ||
        outputs.front().dtype != DType::kFloat32 ||
        outputs.front().shape != std::vector<std::int64_t>{max_frames, kVocabSize} ||
        engine.optimization_profile_count() != 1) {
        throw std::runtime_error("data2vec_audio plan has unexpected engine bindings");
    }

    const auto min = engine.input_profile_shape("audio", 0, ProfileShapeSelector::kMin);
    const auto max = engine.input_profile_shape("audio", 0, ProfileShapeSelector::kMax);
    if (min != std::vector<std::int64_t>{1, 1, 1, kMinSamples} ||
        max != std::vector<std::int64_t>{1, 1, 1, config.max_samples}) {
        throw std::runtime_error("data2vec_audio plan and runtime sample profiles disagree");
    }
}

class Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
        : engine_(std::move(engine)), config_(std::move(config)) {}

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ISpeechTranscription>(*this)};
    }

    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView) override {
        const auto& audio = request.audio;
        if (audio.sample_rate.value_or(kSampleRate) != kSampleRate)
            throw std::invalid_argument("data2vec_audio requires 16000 Hz PCM");
        const auto channels = audio.channels == 0 ? 1U : audio.channels;
        if (channels > kMaxChannels || audio.samples.size() % channels != 0)
            throw std::invalid_argument("data2vec_audio requires complete interleaved PCM frames");
        const auto count = audio.samples.size() / channels;
        if (audio.samples.data() == nullptr || count < static_cast<std::size_t>(kMinSamples) ||
            count > static_cast<std::size_t>(config_.max_samples)) {
            throw std::invalid_argument(
                "data2vec_audio input length is outside the sample profile");
        }

        auto samples =
            mix_mono(audio.samples.data(), static_cast<std::int64_t>(audio.samples.size()),
                     static_cast<std::int32_t>(channels));
        normalize_waveform(samples);
        const auto length = static_cast<std::int64_t>(count);
        Tensor input{samples.data(), {1, 1, 1, length}, DType::kFloat32};
        const auto outputs = engine_->forward({{"audio", input}});
        const auto found = outputs.find("logits");
        const auto frames = feature_frames(length, kKernels, kStrides);
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{frames, kVocabSize}) {
            throw std::runtime_error("data2vec_audio engine returned invalid CTC logits");
        }

        auto decoded = greedy_decode(static_cast<const float*>(found->second.data), frames,
                                     kVocabSize, config_.vocabulary);
        TextResult result;
        result.text = std::move(decoded.text);
        result.token_ids = std::move(decoded.token_ids);
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};

} // namespace
} // namespace trtmc::data2vec_audio

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::data2vec_audio;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("data2vec_audio does not support --kv-cache-size");
    if (context.reader.info().task != internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("data2vec_audio requires speech_transcription");
    auto config = parse_config(section(context.reader, "runtime.json"));
    const auto plan = section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("data2vec_audio engine failed to load");
    validate_engine(*engine, config);
    return new Pipeline(std::move(engine), std::move(config));
}
