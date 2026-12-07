/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sew_d/runtime/ctc.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::sew_d {
namespace {

constexpr std::uint32_t kSampleRate = 16000;
constexpr std::int64_t kMinSamples = 4000;
constexpr std::int64_t kOptSamples = 80000;
constexpr std::int64_t kMaxSamples = 960000;
constexpr std::int64_t kVocabularySize = 32;

const std::vector<std::int32_t> kKernels{10, 3, 1, 3, 1, 3, 1, 3, 1, 2, 1, 2, 1};
const std::vector<std::int32_t> kStrides{5, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1};

struct RuntimeConfig {
    bool normalize;
    std::int64_t max_samples;
    CtcVocabulary vocabulary;
};

std::vector<char> read_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("missing SEW-D bundle section: " + std::string(name));
    return bundle.read_section(name);
}

std::int64_t integer(const nlohmann::json& value, std::int64_t low, std::int64_t high) {
    if (!value.is_number_integer() || value < low || value > high)
        throw std::runtime_error("SEW-D runtime.json integer is outside its allowed range");
    return value.get<std::int64_t>();
}

RuntimeConfig parse_config(const std::vector<char>& bytes) {
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    RuntimeConfig config{};
    config.normalize = json.at("normalize").get<bool>();
    config.max_samples = integer(json.at("max_samples"), kMinSamples, kMaxSamples);
    auto& vocab = config.vocabulary;
    vocab.tokens = json.at("tokens").get<std::vector<std::string>>();
    vocab.blank_token_id =
        static_cast<std::int32_t>(integer(json.at("blank"), 0, kVocabularySize - 1));
    const std::unordered_set<std::string> unique(vocab.tokens.begin(), vocab.tokens.end());
    if (vocab.tokens.size() != kVocabularySize || unique.size() != kVocabularySize ||
        unique.count("") || !unique.count(vocab.word_delimiter_token) ||
        vocab.tokens[static_cast<std::size_t>(vocab.blank_token_id)] != "<pad>") {
        throw std::runtime_error("invalid SEW-D CTC vocabulary");
    }
    return config;
}

void validate_engine(ITrtModule& engine, const RuntimeConfig& config) {
    const auto inputs = engine.input_info();
    const auto outputs = engine.output_info();
    const std::vector<std::int64_t> opt_shape{1, 1, 1, std::min(kOptSamples, config.max_samples)};
    const auto max_frames = feature_frames(config.max_samples, kKernels, kStrides);
    if (inputs.size() != 1 || inputs[0].name != "audio" || inputs[0].dtype != DType::kFloat32 ||
        inputs[0].shape != opt_shape || outputs.size() != 1 || outputs[0].name != "logits" ||
        outputs[0].dtype != DType::kFloat32 ||
        outputs[0].shape != std::vector<std::int64_t>{max_frames, kVocabularySize} ||
        engine.optimization_profile_count() != 1 ||
        engine.input_profile_shape("audio", 0, ProfileShapeSelector::kMin) !=
            std::vector<std::int64_t>{1, 1, 1, kMinSamples} ||
        engine.input_profile_shape("audio", 0, ProfileShapeSelector::kMax) !=
            std::vector<std::int64_t>{1, 1, 1, config.max_samples}) {
        throw std::runtime_error("SEW-D engine I/O or profile does not match the bundle");
    }
}

class Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
        : engine_(std::move(engine)), config_(std::move(config)) {}

    const char* task() const noexcept override {
        return internal::ISpeechTranscription::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ISpeechTranscription>(*this)};
    }

    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView) override {
        const auto& audio = request.audio;
        if (request.source_language && *request.source_language != "en")
            throw std::invalid_argument("SEW-D Tiny supports English transcription");
        if (audio.sample_rate.value_or(kSampleRate) != kSampleRate)
            throw std::invalid_argument("SEW-D requires 16000 Hz PCM audio");
        const auto channels = audio.channels == 0 ? 1U : audio.channels;
        if (channels > 32 || audio.samples.size() % channels != 0)
            throw std::invalid_argument("invalid SEW-D PCM channel count or frame layout");
        const auto frames = audio.samples.size() / channels;
        if (frames < kMinSamples || frames > static_cast<std::size_t>(config_.max_samples))
            throw std::invalid_argument("SEW-D PCM frame count is outside the bundle's profile");

        auto samples =
            mix_mono(audio.samples.data(), static_cast<std::int64_t>(audio.samples.size()),
                     static_cast<std::int32_t>(channels));
        if (config_.normalize)
            normalize_waveform(samples);
        const auto count = static_cast<std::int64_t>(frames);
        Tensor audio_tensor{samples.data(), {1, 1, 1, count}, DType::kFloat32};
        const auto outputs = engine_->forward({{"audio", audio_tensor}});
        const auto& logits = outputs.at("logits");
        const auto output_frames = feature_frames(count, kKernels, kStrides);
        if (logits.data == nullptr || logits.dtype != DType::kFloat32 ||
            logits.shape != std::vector<std::int64_t>{output_frames, kVocabularySize}) {
            throw std::runtime_error("invalid SEW-D logits from TensorRT");
        }

        auto decoded = greedy_decode(static_cast<const float*>(logits.data), output_frames,
                                     kVocabularySize, config_.vocabulary);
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
} // namespace trtmc::sew_d

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("sew_d does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("unsupported SEW-D task");

    auto config =
        trtmc::sew_d::parse_config(trtmc::sew_d::read_section(context.reader, "runtime.json"));
    const auto plan = trtmc::sew_d::read_section(context.reader, "model.plan");
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("SEW-D TensorRT engine failed to load");
    trtmc::sew_d::validate_engine(*engine, config);
    return new trtmc::sew_d::Pipeline(std::move(engine), std::move(config));
}
