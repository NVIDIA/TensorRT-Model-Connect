/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moonshine/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::moonshine {
namespace {
const internal::ConfigField transcription_fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt, "Maximum transcript tokens"},
};

Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}

std::vector<float> copy_output(const TensorMap& outputs, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || !found->second.data)
        throw std::runtime_error("moonshine invalid engine output: " + name);
    const auto* start = static_cast<const float*>(found->second.data);
    std::vector<float> result(start, start + found->second.numel());
    if (!std::all_of(result.begin(), result.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("moonshine nonfinite engine output: " + name);
    return result;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> tokenizer, Config config)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      config_(config) {
    if (!encoder_ || !encoder_->ok() || !decoder_ || !decoder_->ok() || !tokenizer_ ||
        config_.vocab_size <= 0 || config_.num_layers <= 0 || config_.hidden_size <= 0 ||
        config_.max_sequence_length <= 0 || config_.max_samples < 895 ||
        config_.encoder_frames <= 0 || config_.sample_rate != 16000 ||
        config_.decoder_start_token_id < 0 ||
        config_.decoder_start_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("moonshine invalid encoder or decoder geometry");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ISpeechTranscription>(*this, transcription_fields)};
}

TextResult Pipeline::run(const internal::SpeechTranscriptionRequest& input,
                         internal::ConfigView options) {
    internal::validate_config(transcription_fields, options);
    const auto& audio = input.audio;
    if (audio.channels != 1 ||
        audio.samples.size() > static_cast<std::size_t>(config_.max_samples) ||
        audio.sample_rate.value_or(16000) != 16000 || input.source_language.value_or("en") != "en")
        throw std::invalid_argument(
            "moonshine requires mono 16000 Hz English audio within the bundle capacity");
    const auto limit =
        internal::config_get<int64_t>(options, transcription_fields, "max_new_tokens")
            .value_or(default_max_output_tokens());
    if (limit <= 0 || limit > config_.max_sequence_length)
        throw std::invalid_argument("moonshine output limit exceeds the bundle decoder capacity");
    TranscriptionConfig request;
    request.input_sample_rate = 16000;
    request.max_output_tokens = static_cast<std::int32_t>(limit);
    return transcribe(audio.samples.data(), static_cast<std::int32_t>(audio.samples.size()),
                      request);
}

std::int32_t Pipeline::default_max_output_tokens() const noexcept {
    return std::min(TranscriptionConfig{}.max_output_tokens, config_.max_sequence_length);
}

TextResult Pipeline::transcribe(const float* samples, std::int32_t count,
                                const TranscriptionConfig& request) {
    if (!samples || count < 895 || count > config_.max_samples ||
        !std::all_of(samples, samples + count, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument(
            "moonshine requires finite mono audio within the bundle sample capacity");
    if ((request.input_sample_rate != 0 && request.input_sample_rate != config_.sample_rate) ||
        request.beam_size != 1 || request.length_penalty != 1.0F || request.timestamps ||
        request.task != TranscriptionTask::kTranscribe || request.source_language != "en" ||
        request.target_language != "en" || !request.punctuation ||
        request.max_input_duration_seconds != 0.0F || request.segment_duration_seconds != 0.0F ||
        request.segment_min_duration_seconds != 0.0F || request.segment_overlap_seconds != 0.0F ||
        request.lcs_merge)
        throw std::invalid_argument(
            "moonshine supports unsegmented greedy English transcription at 16000 Hz");
    const auto limit = request.max_output_tokens;
    if (limit <= 0 || limit > config_.max_sequence_length)
        throw std::invalid_argument("moonshine output limit exceeds the bundle decoder capacity");
    std::vector<float> audio(config_.max_samples, 0.0F);
    std::copy_n(samples, count, audio.begin());
    std::vector<float> mask(config_.encoder_frames, 0.0F);
    for (std::int32_t index = 0; index < config_.encoder_frames; ++index)
        mask[index] = index * 384 < count ? 1.0F : 0.0F;
    const std::lock_guard lock(transcription_mutex_);
    auto encoded =
        copy_output(encoder_->forward({
                        {"input_values", tensor(audio.data(), {1, 1, config_.max_samples, 1})},
                        {"encoder_mask", tensor(mask.data(), {config_.encoder_frames})},
                    }),
                    "encoder_hidden_states", {config_.encoder_frames, config_.hidden_size});
    const auto capacity = config_.max_sequence_length;
    const auto width = config_.hidden_size;
    const auto cache_count = static_cast<std::size_t>(capacity) * width;
    std::vector<std::vector<float>> keys(config_.num_layers, std::vector<float>(cache_count));
    std::vector<std::vector<float>> values(config_.num_layers, std::vector<float>(cache_count));
    auto token = config_.decoder_start_token_id;
    TextResult result;
    for (std::int32_t position = 0; position < limit; ++position) {
        TensorMap inputs{
            {"input_ids", tensor(&token, {1}, DType::kInt32)},
            {"position", tensor(&position, {1}, DType::kInt32)},
            {"encoder_hidden_states", tensor(encoded.data(), {config_.encoder_frames, width})},
            {"encoder_mask", tensor(mask.data(), {config_.encoder_frames})},
        };
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            inputs["past_k_" + std::to_string(layer)] =
                tensor(keys[layer].data(), {capacity, width});
            inputs["past_v_" + std::to_string(layer)] =
                tensor(values[layer].data(), {capacity, width});
        }
        const auto outputs = decoder_->forward(inputs);
        for (std::int32_t layer = 0; layer < config_.num_layers; ++layer) {
            keys[layer] =
                copy_output(outputs, "present_k_" + std::to_string(layer), {capacity, width});
            values[layer] =
                copy_output(outputs, "present_v_" + std::to_string(layer), {capacity, width});
        }
        const auto logits = copy_output(outputs, "logits", {1, config_.vocab_size});
        token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                          logits.begin());
        result.token_ids.push_back(token);
        if (token == config_.eos_token_id)
            break;
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::moonshine
