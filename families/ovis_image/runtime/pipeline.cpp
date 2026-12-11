/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ovis_image/runtime/pipeline.h"

#include "families/ovis_image/runtime/sampling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::ovis_image {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50}, "Flow Euler steps, 1 through 1000"},
     {"guidance_scale", internal::ConfigKind::F64, 5.0,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable Gaussian initialization seed; replay supplies initial noise directly"}}};
std::vector<float> output(const TensorMap& values, const char* key,
                          const std::vector<int64_t>& expected_shape) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != expected_shape)
        throw std::runtime_error("ovis_image invalid component output");
    const auto count = found->second.numel();
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("ovis_image nonfinite component output");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> denoiser,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : text_(std::move(text)), denoiser_(std::move(denoiser)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!text_ || !denoiser_ || !decoder_ || !text_->ok() || !denoiser_->ok() || !decoder_->ok() ||
        !tokenizer_ || config_.height != 512 || config_.width != 512 ||
        config_.latent_channels != 16 || config_.latent_side != 64 || config_.text_tokens != 256 ||
        config_.text_width != 2048 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "ovis_image requires its published components and fixed image profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("ovis_image schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time > 1 ||
                !std::isfinite(step.delta) || step.delta >= 0)
                throw std::invalid_argument("ovis_image schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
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
        throw internal::ConfigError("ovis_image steps, seed or guidance is invalid");
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("ovis_image currently accepts ASCII prompts");
    auto encode = [&](std::string_view prompt) {
        std::string content(prompt);
        for (std::string_view placeholder : {"<image>", "<video>"}) {
            size_t position = content.find(placeholder);
            if (position == std::string::npos)
                continue;
            std::string compact;
            compact.reserve(content.size());
            size_t copied = 0;
            do {
                compact.append(content, copied, position - copied);
                copied = position + placeholder.size();
                position = content.find(placeholder, copied);
            } while (position != std::string::npos);
            compact.append(content, copied, std::string::npos);
            content.swap(compact);
        }
        if (content.find("<|") != std::string::npos)
            throw std::invalid_argument("ovis_image does not accept tokenizer control tokens");
        auto ids = tokenizer_->encode(config_.prompt_prefix + content + config_.prompt_suffix);
        if (ids.size() > 284)
            ids.resize(284);
        std::vector<int32_t> mask(ids.size(), 1);
        ids.resize(284, config_.pad_token_id);
        mask.resize(284, 0);
        return output(text_->forward({{"input_ids", {ids.data(), {1, 284}, DType::kInt32}},
                                      {"attention_mask", {mask.data(), {1, 284}, DType::kInt32}}}),
                      "conditioning", {1, 256, 2048});
    };
    auto condition = encode(request.prompt);
    auto negative = guidance > 1 ? encode("") : std::vector<float>();
    std::vector<float> latents;
    if (request.initial_latents.empty())
        latents = initial_noise(static_cast<uint64_t>(seed), 16 * 64 * 64);
    else {
        if (request.initial_latents.size() != 16 * 64 * 64)
            throw std::invalid_argument("ovis_image replay requires NCHW [1,16,64,64]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("ovis_image replay values must be finite");
    }
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](std::vector<float>& embedding) {
            return output(
                denoiser_->forward(
                    {{"sample", {latents.data(), {1, 16, 64, 64}, DType::kFloat32}},
                     {"conditioning", {embedding.data(), {1, 256, 2048}, DType::kFloat32}},
                     {"timestep", {&time, {1}, DType::kFloat32}}}),
                "prediction", {1, 16, 64, 64});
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
    internal::ImageResult result;
    result.height = result.width = 512;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels =
        output(decoder_->forward({{"latents", {latents.data(), {1, 16, 64, 64}, DType::kFloat32}}}),
               "image", {1, 512, 512, 3});
    return result;
}
} // namespace trtmc::ovis_image
