/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky22/runtime/pipeline.h"

#include "families/kandinsky22/runtime/sampling.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace trtmc::kandinsky22 {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50}, "DDPM steps, 1 through 999"},
     {"guidance_scale", internal::ConfigKind::F64, 4.0,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable initial and per-step variance noise seed"}}};
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("kandinsky22 invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("kandinsky22 nonfinite component output");
    return result;
}
void finite(Span<const float> values) {
    for (float value : values)
        if (!std::isfinite(value))
            throw std::invalid_argument("kandinsky22 input values must be finite");
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> denoiser, std::unique_ptr<ITrtModule> decoder,
                   RuntimeConfig config)
    : denoiser_(std::move(denoiser)), decoder_(std::move(decoder)), config_(std::move(config)) {
    if (!denoiser_ || !decoder_ || !denoiser_->ok() || !decoder_->ok() || config_.height != 512 ||
        config_.width != 512 || config_.embedding_size != 1280 || config_.latent_side != 64 ||
        config_.latent_channels != 4 || config_.schedules.size() != 1000)
        throw std::invalid_argument("kandinsky22 requires its complete fixed decoder profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("kandinsky22 invalid schedule length");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time >= 1000 ||
                !std::isfinite(step.alpha_sqrt) || step.alpha_sqrt <= 0 ||
                !std::isfinite(step.beta_sqrt) || step.beta_sqrt < 0 ||
                !std::isfinite(step.original_coeff) || step.original_coeff < 0 ||
                !std::isfinite(step.sample_coeff) || step.sample_coeff < 0 ||
                !std::isfinite(step.noise_std) || step.noise_std < 0)
                throw std::invalid_argument("kandinsky22 invalid schedule coefficients");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IEmbeddingToImage>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::EmbeddingToImageRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 50, seed = 0;
    double guidance = 4;
    for (const auto& item : config) {
        if (item.name == "num_steps")
            steps = internal::config_value_as<int64_t>(item.value);
        else if (item.name == "seed")
            seed = internal::config_value_as<int64_t>(item.value);
        else if (item.name == "guidance_scale")
            guidance = internal::config_value_as<double>(item.value);
    }
    if (steps < 1 || steps > 999 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw internal::ConfigError("kandinsky22 invalid steps, seed or guidance");
    if (request.embedding.size() != 1280 ||
        (!request.negative_embedding.empty() && request.negative_embedding.size() != 1280))
        throw std::invalid_argument("kandinsky22 requires 1280-coordinate conditioning vectors");
    finite(request.embedding);
    finite(request.negative_embedding);
    finite(request.initial_latents);
    std::vector<float> condition(request.embedding.begin(), request.embedding.end()),
        negative(1280, 0);
    if (!request.negative_embedding.empty())
        negative.assign(request.negative_embedding.begin(), request.negative_embedding.end());
    NoiseStream random(static_cast<uint64_t>(seed));
    auto latents = random.normal(4 * 64 * 64);
    if (!request.initial_latents.empty()) {
        if (request.initial_latents.size() != latents.size())
            throw std::invalid_argument("kandinsky22 replay requires NCHW [1,4,64,64]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
    }
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](auto& embedding) {
            return output(
                denoiser_->forward({{"sample", {latents.data(), {1, 4, 64, 64}, DType::kFloat32}},
                                    {"timestep", {&time, {1}, DType::kFloat32}},
                                    {"embedding", {embedding.data(), {1, 1280}, DType::kFloat32}}}),
                "prediction", latents.size());
        };
        auto prediction = predict(condition);
        if (guidance > 1) {
            const auto null_prediction = predict(negative);
            for (size_t i = 0; i < latents.size(); ++i)
                prediction[i] = null_prediction[i] +
                                static_cast<float>(guidance) * (prediction[i] - null_prediction[i]);
        }
        const auto noise =
            step.time > 0 ? random.normal(latents.size()) : std::vector<float>(latents.size(), 0);
        for (size_t i = 0; i < latents.size(); ++i)
            latents[i] =
                ddpm_step(latents[i], prediction[i], noise[i], step.alpha_sqrt, step.beta_sqrt,
                          step.original_coeff, step.sample_coeff, step.noise_std);
    }
    internal::ImageResult result;
    result.height = result.width = 512;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels =
        output(decoder_->forward({{"latents", {latents.data(), {1, 4, 64, 64}, DType::kFloat32}}}),
               "image", 512 * 512 * 3);
    return result;
}
} // namespace trtmc::kandinsky22
