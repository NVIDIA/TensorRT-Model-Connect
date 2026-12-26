/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx2/runtime/pipeline.h"

#include "families/ltx2/runtime/rng.h"
#include "families/ltx2/runtime/trace.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::ltx2 {
namespace {

Tensor tensor(std::vector<float>& values, std::vector<std::int64_t> shape) {
    return {values.data(), std::move(shape), DType::kFloat32};
}
Tensor tensor(std::vector<std::int32_t>& values, std::vector<std::int64_t> shape) {
    return {values.data(), std::move(shape), DType::kInt32};
}
std::vector<float> output(const TensorMap& outputs, const char* name,
                          const std::vector<std::int64_t>& shape) {
    const auto& value = outputs.at(name);
    if (!value.data || value.dtype != DType::kFloat32 || value.shape != shape)
        throw std::runtime_error(std::string("LTX-2 invalid engine output: ") + name);
    const auto* data = static_cast<const float*>(value.data);
    std::vector<float> result(data, data + value.numel());
    for (const auto item : result)
        if (!std::isfinite(item))
            throw std::runtime_error(std::string("LTX-2 nonfinite engine output: ") + name);
    return result;
}

} // namespace

Pipeline::Pipeline(Modules modules, RuntimeConfig config, Tokenizer tokenizer)
    : modules_(std::move(modules)), config_(std::move(config)), tokenizer_(std::move(tokenizer)),
      fields_{{"seed", internal::ConfigKind::I64, internal::ConfigValue{std::int64_t{42}},
               "NumPy-compatible MT19937 seed in [0,4294967295]"},
              {"guidance_scale", internal::ConfigKind::F64,
               internal::ConfigValue{static_cast<double>(config_.guidance_scale)},
               "Classifier-free guidance strength"}} {}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToAudioVideo>(*this, {fields_.data(), fields_.size()})};
}

Pipeline::TextFeatures Pipeline::encode(std::string_view prompt, Trace* trace,
                                        const std::string& prefix) {
    auto input = tokenizer_.encode(prompt, static_cast<std::size_t>(config_.text_length));
    const std::vector<std::int64_t> text_shape{1, config_.text_length};
    if (trace) {
        trace->tensor(prefix + "_input_ids", input.ids, text_shape);
        trace->tensor(prefix + "_attention_mask", input.mask, text_shape);
    }
    auto text = modules_.text->forward({{"input_ids", tensor(input.ids, text_shape)},
                                        {"attention_mask", tensor(input.mask, text_shape)}});
    auto embeddings = output(text, "prompt_embeds", {1, config_.text_length, 3840 * 49});
    if (trace)
        trace->tensor(prefix + "_prompt_embeds", embeddings, {1, config_.text_length, 3840 * 49});
    return {std::move(embeddings), std::move(input.mask)};
}

Pipeline::TextContext Pipeline::connect(TextFeatures negative, TextFeatures positive,
                                        Trace* trace) {
    // The public Task accepts one prompt. Its internal CFG batch follows the
    // upstream negative-then-positive ordering for both connectors and denoiser.
    negative.embeddings.insert(negative.embeddings.end(), positive.embeddings.begin(),
                               positive.embeddings.end());
    negative.mask.insert(negative.mask.end(), positive.mask.begin(), positive.mask.end());
    auto connected = modules_.connectors->forward(
        {{"prompt_embeds", tensor(negative.embeddings, {2, config_.text_length, 3840 * 49})},
         {"attention_mask", tensor(negative.mask, {2, config_.text_length})}});
    TextContext result{output(connected, "video_context", {2, config_.text_length, 3840}),
                       output(connected, "audio_context", {2, config_.text_length, 3840}),
                       output(connected, "text_mask", {2, config_.text_length})};
    for (const auto item : result.mask)
        if (item != 0.0F && item != 1.0F)
            throw std::runtime_error("LTX-2 text connector returned a nonbinary mask");
    if (trace)
        for (std::size_t batch = 0; batch < 2; ++batch) {
            const std::string prefix = batch == 0 ? "negative" : "positive";
            const auto context_size = static_cast<std::size_t>(config_.text_length) * 3840;
            const auto mask_size = static_cast<std::size_t>(config_.text_length);
            trace->tensor(prefix + "_video_context",
                          std::vector<float>(result.video.begin() + batch * context_size,
                                             result.video.begin() + (batch + 1) * context_size),
                          {1, config_.text_length, 3840});
            trace->tensor(prefix + "_audio_context",
                          std::vector<float>(result.audio.begin() + batch * context_size,
                                             result.audio.begin() + (batch + 1) * context_size),
                          {1, config_.text_length, 3840});
            trace->tensor(prefix + "_text_mask",
                          std::vector<float>(result.mask.begin() + batch * mask_size,
                                             result.mask.begin() + (batch + 1) * mask_size),
                          {1, config_.text_length});
        }
    return result;
}

std::pair<std::vector<float>, std::vector<float>> Pipeline::velocity(std::vector<float>& video,
                                                                     std::vector<float>& audio,
                                                                     TextContext& context,
                                                                     float timestep) {
    std::vector<float> time{timestep, timestep};
    std::vector<float> paired_video;
    paired_video.reserve(video.size() * 2);
    paired_video.insert(paired_video.end(), video.begin(), video.end());
    paired_video.insert(paired_video.end(), video.begin(), video.end());
    std::vector<float> paired_audio;
    paired_audio.reserve(audio.size() * 2);
    paired_audio.insert(paired_audio.end(), audio.begin(), audio.end());
    paired_audio.insert(paired_audio.end(), audio.begin(), audio.end());
    auto values = modules_.joint->forward(
        {{"video_latents", tensor(paired_video, {2, config_.video_tokens, 128})},
         {"audio_latents", tensor(paired_audio, {2, config_.audio_tokens, 128})},
         {"video_context", tensor(context.video, {2, config_.text_length, 3840})},
         {"audio_context", tensor(context.audio, {2, config_.text_length, 3840})},
         {"text_mask", tensor(context.mask, {2, config_.text_length})},
         {"timestep", tensor(time, {2})}});
    return {output(values, "video_velocity", {2, config_.video_tokens, 128}),
            output(values, "audio_velocity", {2, config_.audio_tokens, 128})};
}

internal::AudioVideoResult Pipeline::run(const internal::TextToAudioVideoRequest& request,
                                         internal::ConfigView supplied) {
    internal::validate_config({fields_.data(), fields_.size()}, supplied);
    const auto seed =
        *internal::config_get<std::int64_t>(supplied, {fields_.data(), fields_.size()}, "seed");
    const auto guidance =
        *internal::config_get<double>(supplied, {fields_.data(), fields_.size()}, "guidance_scale");
    const auto seed_value = sampling_seed(seed);
    if (!std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw std::invalid_argument("LTX-2 guidance_scale must be finite and nonnegative");
    const auto started = std::chrono::steady_clock::now();
    Trace trace;
    trace.request({{"prompt", std::string(request.prompt)},
                   {"negative_prompt", ""},
                   {"seed", seed},
                   {"guidance_scale", guidance},
                   {"width", config_.width},
                   {"height", config_.height},
                   {"num_frames", config_.frames},
                   {"fps", config_.fps},
                   {"text_length", config_.text_length},
                   {"video_tokens", config_.video_tokens},
                   {"audio_tokens", config_.audio_tokens},
                   {"num_steps", config_.timesteps.size()}});
    trace.tensor("scheduler_sigmas", config_.sigmas,
                 {static_cast<std::int64_t>(config_.sigmas.size())});
    trace.tensor("scheduler_timesteps", config_.timesteps,
                 {static_cast<std::int64_t>(config_.timesteps.size())});
    auto positive = encode(request.prompt, trace.enabled() ? &trace : nullptr, "positive");
    auto negative = encode("", trace.enabled() ? &trace : nullptr, "negative");
    auto context =
        connect(std::move(negative), std::move(positive), trace.enabled() ? &trace : nullptr);
    const auto prepared = std::chrono::steady_clock::now();
    NormalGenerator random(seed_value);
    const auto video_tokens = static_cast<std::size_t>(config_.video_tokens);
    const auto audio_tokens = static_cast<std::size_t>(config_.audio_tokens);
    std::vector<float> video(video_tokens * 128), audio(audio_tokens * 128);
    // RandomState supplies CTHW video noise, then [8, A, 16] audio noise.
    // Pack only after drawing in those native upstream storage orders.
    for (std::size_t channel = 0; channel < 128; ++channel)
        for (std::size_t token = 0; token < video_tokens; ++token)
            video[token * 128 + channel] = static_cast<float>(random.normal());
    for (std::size_t channel = 0; channel < 8; ++channel)
        for (std::size_t token = 0; token < audio_tokens; ++token)
            for (std::size_t mel = 0; mel < 16; ++mel)
                audio[token * 128 + channel * 16 + mel] = static_cast<float>(random.normal());
    trace.tensor("initial_video", video, {1, config_.video_tokens, 128});
    trace.tensor("initial_audio", audio, {1, config_.audio_tokens, 128});
    for (std::size_t step = 0; step < config_.timesteps.size(); ++step) {
        auto [paired_video, paired_audio] =
            velocity(video, audio, context, config_.timesteps[step]);
        const auto* negative_video = paired_video.data();
        auto* positive_video = paired_video.data() + video.size();
        const auto* negative_audio = paired_audio.data();
        auto* positive_audio = paired_audio.data() + audio.size();
        if (step == 0 && trace.enabled()) {
            trace.tensor("first_timestep", std::vector<float>{config_.timesteps[step]}, {1});
            trace.tensor("first_positive_video_velocity",
                         std::vector<float>(positive_video, positive_video + video.size()),
                         {1, config_.video_tokens, 128});
            trace.tensor("first_positive_audio_velocity",
                         std::vector<float>(positive_audio, positive_audio + audio.size()),
                         {1, config_.audio_tokens, 128});
            trace.tensor("first_negative_video_velocity",
                         std::vector<float>(negative_video, negative_video + video.size()),
                         {1, config_.video_tokens, 128});
            trace.tensor("first_negative_audio_velocity",
                         std::vector<float>(negative_audio, negative_audio + audio.size()),
                         {1, config_.audio_tokens, 128});
        }
        const float delta = config_.sigmas[step + 1] - config_.sigmas[step];
        if (guidance > 1.0) {
            const float strength = static_cast<float>(guidance);
            for (std::size_t i = 0; i < video.size(); ++i)
                positive_video[i] =
                    negative_video[i] + strength * (positive_video[i] - negative_video[i]);
            for (std::size_t i = 0; i < audio.size(); ++i)
                positive_audio[i] =
                    negative_audio[i] + strength * (positive_audio[i] - negative_audio[i]);
        }
        if (step == 0 && trace.enabled()) {
            trace.tensor("first_guided_video_velocity",
                         std::vector<float>(positive_video, positive_video + video.size()),
                         {1, config_.video_tokens, 128});
            trace.tensor("first_guided_audio_velocity",
                         std::vector<float>(positive_audio, positive_audio + audio.size()),
                         {1, config_.audio_tokens, 128});
        }
        for (std::size_t i = 0; i < video.size(); ++i)
            video[i] += delta * positive_video[i];
        for (std::size_t i = 0; i < audio.size(); ++i)
            audio[i] += delta * positive_audio[i];
        if (step == 0 && trace.enabled()) {
            trace.tensor("first_video_latents", video, {1, config_.video_tokens, 128});
            trace.tensor("first_audio_latents", audio, {1, config_.audio_tokens, 128});
        }
    }
    trace.tensor("final_video_latents", video, {1, config_.video_tokens, 128});
    trace.tensor("final_audio_latents", audio, {1, config_.audio_tokens, 128});
    const auto decoded_video = modules_.video_decode->forward(
        {{"video_latents", tensor(video, {1, config_.video_tokens, 128})}});
    const auto frames =
        output(decoded_video, "frames", {1, 3, config_.frames, config_.height, config_.width});
    trace.tensor("video_decoded_cthw", frames,
                 {1, 3, config_.frames, config_.height, config_.width});
    const auto decoded_audio = modules_.audio_decode->forward(
        {{"audio_latents", tensor(audio, {1, config_.audio_tokens, 128})}});
    const auto& pcm_tensor = decoded_audio.at("pcm");
    if (pcm_tensor.shape.size() != 3 || pcm_tensor.shape[0] != 1 || pcm_tensor.shape[1] != 2 ||
        pcm_tensor.shape[2] <= 0)
        throw std::runtime_error("LTX-2 audio decoder must return [1,2,N] PCM");
    const auto pcm = output(decoded_audio, "pcm", pcm_tensor.shape);
    trace.tensor("audio_decoded_planar", pcm, pcm_tensor.shape);
    internal::AudioVideoResult result;
    auto& images = result.video.frames;
    images.width = config_.width;
    images.height = config_.height;
    images.num_frames = config_.frames;
    images.channels = 3;
    images.pixels.resize(frames.size());
    const auto plane = static_cast<std::size_t>(config_.height) * config_.width;
    for (std::size_t frame = 0; frame < static_cast<std::size_t>(config_.frames); ++frame) {
        result.video.timestamps_seconds.push_back(frame / config_.fps);
        for (std::size_t pixel = 0; pixel < plane; ++pixel)
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto value = frames[(channel * config_.frames + frame) * plane + pixel];
                if (value < 0.0F || value > 1.0F)
                    throw std::runtime_error("LTX-2 decoded frame is outside [0,1]");
                images.pixels[(frame * plane + pixel) * 3 + channel] = value;
            }
    }
    const auto samples_per_channel = static_cast<std::size_t>(pcm_tensor.shape[2]);
    result.audio.samples.resize(pcm.size());
    for (std::size_t sample = 0; sample < samples_per_channel; ++sample)
        for (std::size_t channel = 0; channel < 2; ++channel)
            result.audio.samples[sample * 2 + channel] =
                pcm[channel * samples_per_channel + sample];
    result.audio.channels = 2;
    result.audio.sample_rate = static_cast<std::uint32_t>(config_.sample_rate);
    result.audio_start_seconds = 0.0;
    const auto finished = std::chrono::steady_clock::now();
    result.video.setup_ms = std::chrono::duration<double, std::milli>(prepared - started).count();
    result.video.inference_ms =
        std::chrono::duration<double, std::milli>(finished - prepared).count();
    result.audio.setup_ms = result.video.setup_ms;
    result.audio.inference_ms = result.video.inference_ms;
    trace.tensor("video_thwc", images.pixels, {config_.frames, config_.height, config_.width, 3});
    trace.tensor("audio_interleaved", result.audio.samples,
                 {static_cast<std::int64_t>(samples_per_channel), 2});
    trace.complete();
    return result;
}

} // namespace trtmc::ltx2
