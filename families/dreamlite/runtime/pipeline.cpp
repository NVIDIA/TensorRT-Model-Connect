/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dreamlite/runtime/pipeline.h"

#include "families/dreamlite/runtime/sampling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::dreamlite {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{30}, "Flow Euler steps, 1 through 1000"},
     {"guidance_scale", internal::ConfigKind::F64, 3.5, "Classifier-free guidance coefficient"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "MT19937 and Box-Muller initialization seed"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("dreamlite invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("dreamlite nonfinite component output");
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
        config_.latent_channels != 4 || config_.latent_side != 64 || config_.text_tokens != 200 ||
        config_.text_width != 2048 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "dreamlite requires its published components and fixed image profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("dreamlite schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time > 1000 ||
                !std::isfinite(step.delta) || step.delta >= 0)
                throw std::invalid_argument("dreamlite schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 30, seed = 0;
    double guidance = 3.5;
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
        throw internal::ConfigError("dreamlite steps, seed or guidance is invalid");
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("dreamlite currently accepts ASCII prompts");
    if (request.prompt.size() > 16384)
        throw std::invalid_argument("dreamlite prompt exceeds the 16 KiB input limit");
    if (request.prompt.find("<|") != std::string_view::npos)
        throw std::invalid_argument("dreamlite does not accept tokenizer control tokens");
    if (!request.initial_latents.empty())
        throw std::invalid_argument(
            "dreamlite uses seeded generation and does not support initial-latent replay");
    auto encode = [&](std::string_view prompt) {
        auto ids = tokenizer_->encode(
            config_.prompt_prefix + std::string(prompt) + config_.prompt_suffix, 234);
        if (ids.size() < 35)
            throw std::invalid_argument("dreamlite prompt template is too short");
        return output(
            text_->forward({{"input_ids",
                             {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}}}),
            "conditioning", (ids.size() - 34) * 2048);
    };
    auto condition = encode("[Generate]: " + std::string(request.prompt));
    auto negative = encode("");
    auto latents = initial_noise(static_cast<uint32_t>(seed));
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](std::vector<float>& embedding) {
            return output(
                denoiser_->forward({{"sample", {latents.data(), {1, 4, 64, 64}, DType::kFloat32}},
                                    {"conditioning",
                                     {embedding.data(),
                                      {1, static_cast<int64_t>(embedding.size() / 2048), 2048},
                                      DType::kFloat32}},
                                    {"timestep", {&time, {1}, DType::kFloat32}}}),
                "prediction", latents.size());
        };
        auto prediction = predict(condition);
        if (guidance != 1) {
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
        output(decoder_->forward({{"latents", {latents.data(), {1, 4, 64, 64}, DType::kFloat32}}}),
               "image", 512 * 512 * 3);
    return result;
}
} // namespace trtmc::dreamlite
