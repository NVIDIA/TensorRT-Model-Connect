/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pocket_tts/runtime/pipeline.h"

#include "families/pocket_tts/runtime/prompt.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace trtmc::pocket_tts {
namespace {

using namespace internal;
const ConfigField fields[] = {
    {"temperature", ConfigKind::F64, ConfigValue{0.7}, "Gaussian sampling variance in [0, 10]"},
    {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Sampling seed in [0, 4294967295]"},
};

std::vector<float> output(const TensorMap& tensors, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto& tensor = tensors.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.shape != shape)
        throw std::runtime_error(std::string("Pocket TTS invalid engine output: ") + name);
    const auto* first = static_cast<const float*>(tensor.data);
    const auto* last = first + tensor.numel();
    if (!std::all_of(first, last, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("Pocket TTS nonfinite engine output: ") + name);
    return {first, last};
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> backbone, std::unique_ptr<ITrtModule> flow,
                   std::unique_ptr<ITrtModule> codec, Assets assets,
                   const std::string& tokenizer_model)
    : backbone_(std::move(backbone)), flow_(std::move(flow)), codec_(std::move(codec)),
      assets_(std::move(assets)) {
    if (!tokenizer_.LoadFromSerializedProto(tokenizer_model).ok() ||
        tokenizer_.GetPieceSize() != kVocabulary)
        throw std::runtime_error("Pocket TTS invalid English SentencePiece model");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToSpeech>(*this, fields)};
}

internal::AudioResult Pipeline::run(const internal::TextToSpeechRequest& request,
                                    internal::ConfigView config) {
    using namespace internal;
    validate_config(fields, config);
    const auto temperature = *config_get<double>(config, fields, "temperature");
    const auto seed = *config_get<std::int64_t>(config, fields, "seed");
    if (!std::isfinite(temperature) || temperature < 0 || temperature > 10 || seed < 0 ||
        seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Pocket TTS received an invalid temperature or seed");
    if (request.language && *request.language != "en")
        throw std::invalid_argument("Pocket TTS supports English (en)");

    const auto started = std::chrono::steady_clock::now();
    const auto prompt = prepare_prompt(request.text);
    const std::scoped_lock lock(mutex_);
    std::vector<int> tokens;
    if (!tokenizer_.Encode(prompt.text, &tokens).ok() || tokens.empty() || tokens.size() > 50)
        throw std::invalid_argument("Pocket TTS requires one prompt of 1 to 50 text tokens");
    const auto prompt_length = kVoiceFrames + static_cast<std::int64_t>(tokens.size()) + 1;
    const auto requested_frames = requested_frames_for_words(prompt.words);
    const auto frame_budget =
        std::min({requested_frames, assets_.max_frames, assets_.max_sequence - prompt_length + 1});
    if (frame_budget < 1)
        throw std::invalid_argument("Pocket TTS prompt exceeds this bundle's sequence budget");

    auto embeddings = assets_.voice_embedding;
    embeddings.reserve(static_cast<std::size_t>(prompt_length + frame_budget - 1) * kWidth);
    for (const auto id : tokens) {
        if (id < 0 || id >= kVocabulary || id == tokenizer_.unk_id())
            throw std::invalid_argument("Pocket TTS prompt contains an unsupported token");
        const auto first = assets_.text_embedding.begin() + id * kWidth;
        embeddings.insert(embeddings.end(), first, first + kWidth);
    }
    embeddings.insert(embeddings.end(), assets_.bos_embedding.begin(), assets_.bos_embedding.end());

    std::vector<float> latents;
    latents.reserve(static_cast<std::size_t>(frame_budget) * kLatentWidth);
    std::mt19937 generator(static_cast<std::uint32_t>(seed));
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto deviation = static_cast<float>(std::sqrt(temperature));
    const auto frames_after_eos = prompt.words <= 4 ? kShortEosTailFrames : 3;
    auto stop_frame = requested_frames;
    for (std::int64_t frame = 0; frame < frame_budget && frame < stop_frame; ++frame) {
        const auto output_tensors = backbone_->forward({
            {"embeddings",
             {embeddings.data(), {1, prompt_length + frame, kWidth}, DType::kFloat32}},
        });
        const auto eos = output(output_tensors, "eos", {1, 1}).front();
        if (eos > -4.0F)
            stop_frame = std::min(stop_frame, frame + frames_after_eos);
        auto condition = output(output_tensors, "condition", {1, kWidth});
        std::array<float, kLatentWidth> noise{};
        if (deviation > 0)
            for (float& value : noise)
                value = normal(generator) * deviation;
        const auto sampled = flow_->forward({
            {"noise", {noise.data(), {1, kLatentWidth}, DType::kFloat32}},
            {"condition", {condition.data(), {1, kWidth}, DType::kFloat32}},
        });
        const auto latent = output(sampled, "latent", {1, kLatentWidth});
        latents.insert(latents.end(), latent.begin(), latent.end());
        if (frame + 1 == std::min(stop_frame, frame_budget))
            break;
        const auto next_embedding = output(sampled, "next_embedding", {1, kWidth});
        embeddings.insert(embeddings.end(), next_embedding.begin(), next_embedding.end());
    }
    if (stop_frame > frame_budget)
        throw std::runtime_error("Pocket TTS exceeded the bundle's audio frame budget");
    const auto frames = static_cast<std::int64_t>(latents.size() / kLatentWidth);
    const auto decoded = codec_->forward({
        {"latents", {latents.data(), {1, frames, kLatentWidth}, DType::kFloat32}},
    });
    internal::AudioResult result;
    result.samples = output(decoded, "pcm", {1, 1, frames * kSamplesPerFrame});
    result.sample_rate = 24000;
    result.channels = 1;
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    return result;
}

} // namespace trtmc::pocket_tts
