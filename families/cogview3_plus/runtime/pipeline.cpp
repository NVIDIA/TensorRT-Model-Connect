/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview3_plus/runtime/pipeline.h"

#include "families/cogview3_plus/runtime/sampling.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::cogview3_plus {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50},
      "Deterministic DDIM steps, 1 through 1000"},
     {"guidance_scale", internal::ConfigKind::F64, 5.0,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable Gaussian initialization seed; replay supplies initial noise directly"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("cogview3_plus invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("cogview3_plus nonfinite component output");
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
        config_.latent_channels != 16 || config_.latent_side != 64 || config_.text_tokens != 224 ||
        config_.text_width != 4096 || config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "cogview3_plus requires its published components and fixed image profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        // Preserve the upstream trailing-grid rounding, which can append one
        // terminal time of -1 for some nominal inference-step settings.
        if (config_.schedules[count].size() < count || config_.schedules[count].size() > count + 1)
            throw std::invalid_argument("cogview3_plus schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (step.time < -1 || step.time >= 1000 || !std::isfinite(step.root_alpha) ||
                !std::isfinite(step.root_beta) || !std::isfinite(step.a) || !std::isfinite(step.b))
                throw std::invalid_argument("cogview3_plus schedule coefficients are invalid");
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
        throw internal::ConfigError("cogview3_plus steps, seed or guidance is invalid");
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("cogview3_plus currently accepts ASCII prompts");
    if (request.prompt.find("<extra_id_") != std::string_view::npos)
        throw std::invalid_argument("cogview3_plus does not accept tokenizer control tokens");
    auto ids = tokenizer_->encode(std::string(request.prompt));
    if (ids.empty())
        ids.push_back(config_.eos_token_id);
    if (ids.size() > 224) {
        ids.resize(224);
        ids.back() = config_.eos_token_id;
    }
    ids.resize(224, config_.pad_token_id);
    auto condition = output(text_->forward({{"input_ids", {ids.data(), {1, 224}, DType::kInt32}}}),
                            "conditioning", 224 * 4096);
    std::vector<float> negative(condition.size(), 0);
    std::vector<float> latents;
    if (request.initial_latents.empty())
        latents = initial_noise(static_cast<uint64_t>(seed), 16 * 64 * 64);
    else {
        if (request.initial_latents.size() != 16 * 64 * 64)
            throw std::invalid_argument("cogview3_plus replay requires NCHW [1,16,64,64]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("cogview3_plus replay values must be finite");
    }
    for (const auto& step : config_.schedules[steps]) {
        int32_t time = step.time;
        auto predict = [&](std::vector<float>& embedding) {
            return output(
                denoiser_->forward(
                    {{"sample", {latents.data(), {1, 16, 64, 64}, DType::kFloat32}},
                     {"conditioning", {embedding.data(), {1, 224, 4096}, DType::kFloat32}},
                     {"timestep", {&time, {1}, DType::kInt32}}}),
                "prediction", latents.size());
        };
        auto prediction = predict(condition);
        if (guidance > 1) {
            const auto null_prediction = predict(negative);
            for (size_t i = 0; i < prediction.size(); ++i)
                prediction[i] = null_prediction[i] +
                                static_cast<float>(guidance) * (prediction[i] - null_prediction[i]);
        }
        advance(latents, prediction, step);
    }
    internal::ImageResult result;
    result.height = result.width = 512;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels =
        output(decoder_->forward({{"latents", {latents.data(), {1, 16, 64, 64}, DType::kFloat32}}}),
               "image", 512 * 512 * 3);
    return result;
}
} // namespace trtmc::cogview3_plus
