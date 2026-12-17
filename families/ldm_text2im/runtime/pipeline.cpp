/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ldm_text2im/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace trtmc::ldm_text2im {
namespace {
const std::array<internal::ConfigField, 3> fields{{
    {"num_steps", internal::ConfigKind::I64, std::int64_t{50}, "DDIM denoising steps"},
    {"guidance_scale", internal::ConfigKind::F64, 1.0, "Classifier-free guidance; one disables it"},
    {"seed", internal::ConfigKind::I64, std::int64_t{0}, "Initial Gaussian noise seed"},
}};

std::vector<float> output(const TensorMap& outputs, const char* name, std::size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.data == nullptr || found->second.numel() != count)
        throw std::runtime_error("ldm_text2im returned invalid component output: " +
                                 std::string(name));
    const auto* data = static_cast<const float*>(found->second.data);
    return {data, data + count};
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> unet,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : text_(std::move(text)), unet_(std::move(unet)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      scheduler_(config_.alphas_cumprod, config_.num_train_timesteps, config_.steps_offset) {
    if (!text_ || !unet_ || !decoder_ || !text_->ok() || !unet_->ok() || !decoder_->ok() ||
        !tokenizer_)
        throw std::invalid_argument("ldm_text2im requires three engines and its tokenizer");
    if (config_.context_length != 77 || config_.context_width != 1280 ||
        config_.latent_size != 32 || config_.latent_channels != 4 || config_.image_size != 256 ||
        !std::isfinite(config_.scaling_factor) || config_.scaling_factor <= 0)
        throw std::invalid_argument(
            "ldm_text2im runtime geometry does not match its engine profile");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields.data(), fields.size()})};
}

std::vector<float> Pipeline::encode(std::string_view prompt) {
    auto ids = tokenizer_->encode(std::string(prompt));
    if (ids.empty())
        throw std::runtime_error("ldm_text2im tokenizer returned no tokens");
    const auto limit = static_cast<std::size_t>(config_.context_length);
    if (ids.size() > limit) {
        ids.resize(limit);
        ids.back() = config_.eos_token_id;
    }
    ids.resize(limit, config_.pad_token_id);
    Tensor input{ids.data(), {1, config_.context_length}, DType::kInt32};
    return output(text_->forward({{"input_ids", input}}), "hidden_states",
                  limit * static_cast<std::size_t>(config_.context_width));
}

ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView supplied) {
    internal::validate_config({fields.data(), fields.size()}, supplied);
    std::int64_t steps = 50;
    std::int64_t seed = 0;
    double guidance = 1.0;
    for (const auto& entry : supplied) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<std::int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<std::int64_t>(entry.value);
        else if (entry.name == "guidance_scale")
            guidance = internal::config_value_as<double>(entry.value);
    }
    if (steps <= 0 || steps > config_.num_train_timesteps || seed < 0 ||
        seed > std::numeric_limits<std::uint32_t>::max() || !std::isfinite(guidance) ||
        guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw internal::ConfigError("ldm_text2im steps, seed, or guidance scale is invalid");
    const auto count = static_cast<std::size_t>(config_.latent_channels) * config_.latent_size *
                       config_.latent_size;
    if (!request.initial_latents.empty() && request.initial_latents.size() != count)
        throw std::invalid_argument("ldm_text2im initial latents have the wrong shape");
    std::vector<float> latents(count);
    if (request.initial_latents.empty()) {
        std::mt19937 generator(static_cast<std::uint32_t>(seed));
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& value : latents)
            value = normal(generator);
    } else {
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (const auto value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("ldm_text2im initial latents must be finite");
    }
    const auto conditional = encode(request.prompt);
    const bool guided = guidance != 1.0;
    const auto unconditional = guided ? encode("") : std::vector<float>{};
    const auto schedule = scheduler_.timesteps(static_cast<std::int32_t>(steps));
    for (std::size_t index = 0; index < schedule.size(); ++index) {
        float timestep = static_cast<float>(schedule[index]);
        Tensor sample{latents.data(),
                      {1, config_.latent_channels, config_.latent_size, config_.latent_size},
                      DType::kFloat32};
        Tensor time{&timestep, {1}, DType::kFloat32};
        auto denoise = [&](const std::vector<float>& values) {
            Tensor context{const_cast<float*>(values.data()),
                           {1, config_.context_length, config_.context_width},
                           DType::kFloat32};
            return output(
                unet_->forward(
                    {{"sample", sample}, {"timestep", time}, {"encoder_hidden_states", context}}),
                "noise", count);
        };
        auto noise = denoise(conditional);
        if (guided) {
            const auto negative = denoise(unconditional);
            for (std::size_t item = 0; item < count; ++item)
                noise[item] =
                    negative[item] + static_cast<float>(guidance) * (noise[item] - negative[item]);
        }
        const auto previous = index + 1 < schedule.size() ? schedule[index + 1] : -1;
        scheduler_.step(noise.data(), latents.data(), count, schedule[index], previous);
    }
    for (auto& value : latents)
        value /= config_.scaling_factor;
    Tensor input{latents.data(),
                 {1, config_.latent_channels, config_.latent_size, config_.latent_size},
                 DType::kFloat32};
    const auto plane = static_cast<std::size_t>(config_.image_size) * config_.image_size;
    const auto decoded = output(decoder_->forward({{"latents", input}}), "image", 3 * plane);
    ImageResult result;
    result.height = config_.image_size;
    result.width = config_.image_size;
    result.channels = 3;
    result.pixels.resize(3 * plane);
    for (std::size_t pixel = 0; pixel < plane; ++pixel)
        for (std::size_t channel = 0; channel < 3; ++channel)
            result.pixels[pixel * 3 + channel] =
                std::clamp(decoded[channel * plane + pixel] / 2 + 0.5F, 0.0F, 1.0F);
    return result;
}
} // namespace trtmc::ldm_text2im
