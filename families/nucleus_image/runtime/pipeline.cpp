/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nucleus_image/runtime/pipeline.h"

#include "families/nucleus_image/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::nucleus_image {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50}, "Flow Euler steps, 1 through 1000"},
     {"guidance_scale", internal::ConfigKind::F64, 4.0,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable Gaussian initialization seed; replay supplies initial noise directly"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("nucleus_image invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("nucleus_image nonfinite component output");
    return result;
}
} // namespace
Pipeline::Pipeline(EngineLoader engine_loader, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : engine_loader_(std::move(engine_loader)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!engine_loader_ || !tokenizer_ || config_.height != 512 || config_.width != 512 ||
        config_.latent_channels != 16 || config_.latent_side != 64 || config_.text_tokens != 256 ||
        config_.text_width != 4096 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "nucleus_image requires its published components and fixed image profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("nucleus_image schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time > 1 ||
                !std::isfinite(step.delta) || step.delta >= 0)
                throw std::invalid_argument("nucleus_image schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 50, seed = 0;
    double guidance = 4;
    for (const auto& entry : config) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "guidance_scale")
            guidance = internal::config_value_as<double>(entry.value);
    }
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw internal::ConfigError("nucleus_image steps, seed or guidance is invalid");
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("nucleus_image currently accepts ASCII prompts");
    if (request.prompt.find("<|") != std::string_view::npos)
        throw std::invalid_argument("nucleus_image does not accept tokenizer control tokens");
    auto load = [&](const char* name) {
        auto engine = engine_loader_(name);
        if (!engine || !engine->ok())
            throw std::runtime_error("nucleus_image failed to load component");
        return engine;
    };
    // Only one stage's weights need to reside on the device. Copy boundary
    // outputs to owned host buffers before releasing each execution context.
    auto text = load("text.plan");
    auto encode = [&](std::string_view prompt) {
        auto ids =
            tokenizer_->encode(config_.prompt_prefix + std::string(prompt) + config_.prompt_suffix);
        const auto max_tokens = static_cast<size_t>(config_.text_tokens);
        if (ids.size() > max_tokens)
            ids.resize(max_tokens);
        // Match the upstream tokenizer's eight-token alignment. Older
        // bundles carry static text and denoiser engines.
        const size_t tokens = text->input_is_dynamic("input_ids")
                                  ? std::max(size_t{8}, ((ids.size() + 7) / 8) * 8)
                                  : max_tokens;
        const auto sequence = static_cast<int64_t>(tokens);
        std::vector<int32_t> mask(ids.size(), 1);
        ids.resize(tokens, config_.pad_token_id);
        mask.resize(tokens, 0);
        auto embedding =
            output(text->forward({{"input_ids", {ids.data(), {1, sequence}, DType::kInt32}},
                                  {"attention_mask", {mask.data(), {1, sequence}, DType::kInt32}}}),
                   "conditioning", tokens * config_.text_width);
        return std::make_pair(std::move(embedding), std::move(mask));
    };
    auto condition = encode(request.prompt);
    auto negative =
        guidance > 1 ? encode("") : std::pair<std::vector<float>, std::vector<int32_t>>{};
    text.reset();
    std::vector<float> latents;
    if (request.initial_latents.empty())
        latents = initial_noise(static_cast<uint64_t>(seed), 16 * 64 * 64);
    else {
        if (request.initial_latents.size() != 16 * 64 * 64)
            throw std::invalid_argument("nucleus_image replay requires NCHW [1,16,64,64]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("nucleus_image replay values must be finite");
    }
    auto denoiser = load("denoiser.plan");
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](auto& conditioning) {
            const auto sequence = static_cast<int64_t>(conditioning.second.size());
            return output(
                denoiser->forward(
                    {{"sample", {latents.data(), {1, 16, 64, 64}, DType::kFloat32}},
                     {"conditioning",
                      {conditioning.first.data(),
                       {1, sequence, config_.text_width},
                       DType::kFloat32}},
                     {"attention_mask", {conditioning.second.data(), {1, sequence}, DType::kInt32}},
                     {"timestep", {&time, {1}, DType::kFloat32}}}),
                "prediction", latents.size());
        };
        auto prediction = predict(condition);
        if (guidance > 1) {
            const auto null_prediction = predict(negative);
            normalized_guidance(prediction, null_prediction, static_cast<float>(guidance));
        }
        for (size_t i = 0; i < latents.size(); ++i)
            latents[i] = euler_step(latents[i], prediction[i], step.delta);
    }
    denoiser.reset();
    internal::ImageResult result;
    result.height = result.width = 512;
    result.channels = 3;
    result.num_frames = 1;
    auto decoder = load("decoder.plan");
    result.pixels =
        output(decoder->forward({{"latents", {latents.data(), {1, 16, 64, 64}, DType::kFloat32}}}),
               "image", 512 * 512 * 3);
    return result;
}
} // namespace trtmc::nucleus_image
