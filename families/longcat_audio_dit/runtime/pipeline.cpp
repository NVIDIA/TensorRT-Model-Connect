/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_audio_dit/runtime/pipeline.h"

#include "families/longcat_audio_dit/runtime/sampling.h"

#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::longcat_audio_dit {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{16}, "Euler flow steps"},
     {"guidance_scale", internal::ConfigKind::F64, 4.0,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0}, "Initial Gaussian noise seed"}}};
std::vector<float> output(const TensorMap& outputs, const char* name, size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("longcat_audio_dit component output is invalid: " +
                                 std::string(name));
    const auto* data = static_cast<const float*>(found->second.data);
    return {data, data + count};
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> denoiser,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : text_(std::move(text)), denoiser_(std::move(denoiser)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!text_ || !denoiser_ || !decoder_ || !text_->ok() || !denoiser_->ok() || !decoder_->ok() ||
        !tokenizer_ || config_.latent_frames != 11 || config_.latent_dim != 64 ||
        config_.sample_rate != 24000 || config_.output_samples != 22528 ||
        config_.max_text_length != 512 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "longcat_audio_dit requires three engines and the published audio profile");
    if (config_.eos_token_id < 0 || tokenizer_->eos_id() != config_.eos_token_id)
        throw std::invalid_argument("longcat_audio_dit tokenizer and bundle disagree on EOS");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        const auto& schedule = config_.schedules[count];
        if (schedule.time.size() != count || schedule.delta.size() != count)
            throw std::invalid_argument("longcat_audio_dit schedule length is invalid");
        for (size_t i = 0; i < count; ++i)
            if (!std::isfinite(schedule.time[i]) || !std::isfinite(schedule.delta[i]) ||
                schedule.delta[i] <= 0)
                throw std::invalid_argument("longcat_audio_dit schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToAudio>(*this, {fields.data(), fields.size()})};
}
internal::AudioResult Pipeline::run(const internal::TextToAudioRequest& request,
                                    internal::ConfigView supplied) {
    internal::validate_config({fields.data(), fields.size()}, supplied);
    int64_t steps = 16, seed = 0;
    double guidance = 4;
    for (const auto& entry : supplied) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "guidance_scale")
            guidance = internal::config_value_as<double>(entry.value);
    }
    if (steps <= 0 || steps > 1000 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw internal::ConfigError("longcat_audio_dit steps, seed or guidance is invalid");
    auto ids = tokenizer_->encode(normalize_prompt(std::string(request.prompt)));
    if (ids.empty())
        ids.push_back(config_.eos_token_id);
    if (ids.size() > 512) {
        ids.resize(512);
        ids.back() = config_.eos_token_id;
    }
    const auto length = static_cast<int64_t>(ids.size());
    const auto start = std::chrono::steady_clock::now();
    auto condition =
        output(text_->forward({{"input_ids", {ids.data(), {1, length}, DType::kInt32}}}),
               "conditioning", ids.size() * 768);
    std::vector<float> null_condition(condition.size(), 0);
    auto latents = initial_noise(static_cast<uint64_t>(seed), 11 * 64);
    const auto& schedule = config_.schedules[steps];
    for (size_t step = 0; step < schedule.time.size(); ++step) {
        float time = schedule.time[step];
        auto denoise = [&](std::vector<float>& embedding) {
            return output(
                denoiser_->forward(
                    {{"sample", {latents.data(), {1, 11, 64}, DType::kFloat32}},
                     {"timestep", {&time, {1}, DType::kFloat32}},
                     {"conditioning", {embedding.data(), {1, length, 768}, DType::kFloat32}}}),
                "flow", latents.size());
        };
        auto flow = denoise(condition);
        if (guidance > 1) {
            const auto negative = denoise(null_condition);
            for (size_t i = 0; i < flow.size(); ++i)
                flow[i] = negative[i] + (flow[i] - negative[i]) * static_cast<float>(guidance);
        }
        for (size_t i = 0; i < latents.size(); ++i)
            latents[i] += schedule.delta[step] * flow[i];
    }
    internal::AudioResult result;
    result.samples =
        output(decoder_->forward({{"latents", {latents.data(), {1, 11, 64}, DType::kFloat32}}}),
               "waveform", 22528);
    for (const auto value : result.samples)
        if (!std::isfinite(value))
            throw std::runtime_error("longcat_audio_dit waveform is nonfinite");
    result.sample_rate = 24000;
    result.channels = 1;
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace trtmc::longcat_audio_dit
