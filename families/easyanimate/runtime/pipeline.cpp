/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/easyanimate/runtime/pipeline.h"

#include "families/easyanimate/runtime/sampling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::easyanimate {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50}, "Flow Euler steps, 1 through 1000"},
     {"guidance_scale", internal::ConfigKind::F64, 5.0,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable Gaussian initialization seed; replay supplies initial noise directly"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("easyanimate invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("easyanimate nonfinite component output");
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
        config_.latent_channels != 16 || config_.latent_side != 32 || config_.text_tokens != 256 ||
        config_.text_width != 3584 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "easyanimate requires its published components and fixed video profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("easyanimate schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time > 1000 ||
                !std::isfinite(step.delta) || step.delta >= 0)
                throw std::invalid_argument("easyanimate schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields.data(), fields.size()})};
}
internal::VideoResult Pipeline::run(const internal::TextToVideoRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 50, seed = 0;
    double guidance = 5;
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
        throw internal::ConfigError("easyanimate steps, seed or guidance is invalid");
    for (size_t i = 0; i < request.prompt.size();) {
        const auto first = static_cast<unsigned char>(request.prompt[i++]);
        if (first < 128)
            continue;
        if ((first & 0xf0) != 0xe0 || i + 1 >= request.prompt.size())
            throw std::invalid_argument("easyanimate accepts ASCII and basic CJK text");
        const auto second = static_cast<unsigned char>(request.prompt[i++]);
        const auto third = static_cast<unsigned char>(request.prompt[i++]);
        if ((second & 0xc0) != 0x80 || (third & 0xc0) != 0x80)
            throw std::invalid_argument("easyanimate text must be valid UTF-8");
        const uint32_t point = ((first & 0x0f) << 12) | ((second & 0x3f) << 6) | (third & 0x3f);
        if (!((point >= 0x4e00 && point <= 0x9fff) || point == 0x3001 || point == 0x3002 ||
              point == 0xff01 || point == 0xff0c || point == 0xff1a || point == 0xff1b ||
              point == 0xff1f))
            throw std::invalid_argument(
                "easyanimate accepts ASCII, basic CJK ideographs and CJK punctuation");
    }
    if (request.prompt.find("<|") != std::string_view::npos)
        throw std::invalid_argument("easyanimate does not accept tokenizer control tokens");
    auto encode = [&](std::string_view prompt) {
        auto ids =
            tokenizer_->encode(config_.prompt_prefix + std::string(prompt) + config_.prompt_suffix);
        if (ids.size() > 256)
            ids.resize(256);
        std::vector<int32_t> mask(ids.size(), 1);
        ids.resize(256, config_.pad_token_id);
        mask.resize(256, 0);
        return output(text_->forward({{"input_ids", {ids.data(), {1, 256}, DType::kInt32}},
                                      {"attention_mask", {mask.data(), {1, 256}, DType::kInt32}}}),
                      "conditioning", 256 * 3584);
    };
    auto condition = encode(request.prompt);
    auto negative = guidance > 1 ? encode("") : std::vector<float>();
    std::vector<float> latents;
    if (request.initial_latents.empty())
        latents = initial_noise(static_cast<uint64_t>(seed), 16 * 3 * 32 * 32);
    else {
        if (request.initial_latents.size() != 16 * 3 * 32 * 32)
            throw std::invalid_argument("easyanimate replay requires NCHW [1,16,3,32,32]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("easyanimate replay values must be finite");
    }
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](std::vector<float>& embedding) {
            return output(
                denoiser_->forward(
                    {{"sample", {latents.data(), {1, 16, 3, 32, 32}, DType::kFloat32}},
                     {"conditioning", {embedding.data(), {1, 256, 3584}, DType::kFloat32}},
                     {"timestep", {&time, {1}, DType::kFloat32}}}),
                "prediction", latents.size());
        };
        auto prediction = predict(condition);
        if (guidance > 1) {
            const auto null_prediction = predict(negative);
            for (size_t i = 0; i < prediction.size(); ++i)
                prediction[i] = null_prediction[i] +
                                static_cast<float>(guidance) * (prediction[i] - null_prediction[i]);
        }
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
} // namespace trtmc::easyanimate
