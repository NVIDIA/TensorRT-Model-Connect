/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/motif_video/runtime/pipeline.h"

#include "families/motif_video/runtime/guidance.h"
#include "families/motif_video/runtime/sampling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::motif_video {
namespace {
const std::array<internal::ConfigField, 2> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50}, "Flow Euler steps, 1 through 1000"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable Gaussian initialization seed; replay supplies initial noise directly"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("motif_video invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("motif_video nonfinite component output");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> denoiser,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : text_(std::move(text)), denoiser_(std::move(denoiser)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!text_ || !denoiser_ || !decoder_ || !text_->ok() || !denoiser_->ok() || !decoder_->ok() ||
        !tokenizer_ || config_.height != 256 || config_.width != 256 ||
        config_.latent_channels != 16 || config_.latent_side != 32 || config_.text_tokens != 512 ||
        config_.text_width != 2560 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "motif_video requires its published components and fixed video profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("motif_video schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time > 1000 ||
                !std::isfinite(step.delta) || step.delta >= 0)
                throw std::invalid_argument("motif_video schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields.data(), fields.size()})};
}
internal::VideoResult Pipeline::run(const internal::TextToVideoRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 50, seed = 0;
    for (const auto& entry : config) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
    }
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<uint32_t>::max())
        throw internal::ConfigError("motif_video steps or seed is invalid");
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("motif_video currently accepts ASCII prompts");
    if (request.prompt.find("<|") != std::string_view::npos)
        throw std::invalid_argument("motif_video does not accept tokenizer control tokens");
    auto tokens = [&](std::string_view prompt) {
        auto ids = tokenizer_->encode(std::string(prompt));
        if (ids.size() > 512)
            ids.resize(512);
        std::vector<int32_t> mask(ids.size(), 1);
        ids.resize(512, config_.pad_token_id);
        mask.resize(512, 0);
        return std::make_pair(std::move(ids), std::move(mask));
    };
    auto positive = tokens(request.prompt), negative_tokens = tokens("");
    auto encode = [&](std::pair<std::vector<int32_t>, std::vector<int32_t>>& value) {
        return output(
            text_->forward({{"input_ids", {value.first.data(), {1, 512}, DType::kInt32}},
                            {"attention_mask", {value.second.data(), {1, 512}, DType::kInt32}}}),
            "conditioning", 512 * 2560);
    };
    auto condition = encode(positive), negative = encode(negative_tokens);
    std::vector<float> latents;
    if (request.initial_latents.empty())
        latents = initial_noise(static_cast<uint64_t>(seed), 16 * 3 * 32 * 32);
    else {
        if (request.initial_latents.size() != 16 * 3 * 32 * 32)
            throw std::invalid_argument("motif_video replay requires NCHW [1,16,3,32,32]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("motif_video replay values must be finite");
    }
    std::vector<float> momentum;
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](std::vector<float>& embedding, std::vector<int32_t>& mask) {
            return output(
                denoiser_->forward(
                    {{"sample", {latents.data(), {1, 16, 3, 32, 32}, DType::kFloat32}},
                     {"conditioning", {embedding.data(), {1, 512, 2560}, DType::kFloat32}},
                     {"attention_mask", {mask.data(), {1, 512}, DType::kInt32}},
                     {"timestep", {&time, {1}, DType::kFloat32}}}),
                "prediction", latents.size());
        };
        const auto conditional = predict(condition, positive.second);
        const auto unconditional = predict(negative, negative_tokens.second);
        auto prediction = adaptive_guidance(conditional, unconditional, momentum);
        for (size_t i = 0; i < latents.size(); ++i)
            latents[i] = latents[i] + step.delta * prediction[i];
    }
    internal::VideoResult result;
    result.frames.height = result.frames.width = 256;
    result.frames.channels = 3;
    result.frames.num_frames = 9;
    result.frames.pixels = output(
        decoder_->forward({{"latents", {latents.data(), {1, 16, 3, 32, 32}, DType::kFloat32}}}),
        "video", 9 * 256 * 256 * 3);
    return result;
}
} // namespace trtmc::motif_video
