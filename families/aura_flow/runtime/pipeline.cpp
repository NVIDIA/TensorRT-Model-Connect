/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aura_flow/runtime/pipeline.h"

#include "families/aura_flow/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::aura_flow {
namespace {

std::int64_t extent(const nlohmann::json& root, const char* key, std::int64_t limit) {
    const auto& entry = root.at(key);
    if (!entry.is_number_integer())
        throw std::invalid_argument(std::string("AuraFlow expected an integer for ") + key);
    const auto value = entry.get<std::int64_t>();
    if (value < 1 || value > limit)
        throw std::invalid_argument(std::string("AuraFlow invalid dimension: ") + key);
    return value;
}

void validate_tensor(const ITrtModule& module, const char* name,
                     const std::vector<std::int64_t>& shape, DType dtype, bool input) {
    const bool present = input ? module.has_input(name) : module.has_output(name);
    if (!present || module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("AuraFlow engine tensor contract mismatch: ") +
                                    name);
}

void validate_batch_tensor(const ITrtModule& module, const char* name,
                           const std::vector<std::int64_t>& tail_shape, DType dtype, bool input,
                           bool dynamic) {
    const bool present = input ? module.has_input(name) : module.has_output(name);
    const auto shape = present ? module.tensor_shape(name) : std::vector<std::int64_t>{};
    if (!present || module.tensor_dtype(name) != dtype || shape.size() != tail_shape.size() + 1)
        throw std::invalid_argument(std::string("AuraFlow engine tensor contract mismatch: ") +
                                    name);
    for (std::size_t i = 0; i < tail_shape.size(); ++i) {
        if (shape[i + 1] != tail_shape[i])
            throw std::invalid_argument(std::string("AuraFlow engine tensor contract mismatch: ") +
                                        name);
    }
    if (!dynamic) {
        if (shape[0] != 1)
            throw std::invalid_argument(std::string("AuraFlow engine tensor contract mismatch: ") +
                                        name);
        return;
    }
    if (input) {
        const auto min_shape = module.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
        const auto max_shape = module.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
        if (min_shape.empty() || max_shape.empty() || min_shape[0] > 1 || max_shape[0] < 2)
            throw std::invalid_argument(
                std::string("AuraFlow dynamic denoiser profile must cover batch [1, 2]: ") + name);
    }
}

std::vector<float> copy_output(const TensorMap& output, const char* name, std::size_t size) {
    const auto& tensor = output.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.numel() != size)
        throw std::runtime_error(std::string("AuraFlow engine returned an invalid tensor: ") +
                                 name);
    const auto* start = static_cast<const float*>(tensor.data);
    return {start, start + size};
}

} // namespace

Dimensions parse_dimensions(std::string_view json) {
    const auto root = nlohmann::json::parse(json);
    const Dimensions config{
        extent(root, "height", 1536),
        extent(root, "width", 1536),
        extent(root, "text_length", 256),
        extent(root, "context_width", 4096),
        extent(root, "vocabulary", 1000000),
        extent(root, "latent_channels", 16),
        extent(root, "latent_height", 192),
        extent(root, "latent_width", 192),
        root.at("scheduler_shift").get<double>(),
    };
    if (config.height != 8 * config.latent_height || config.width != 8 * config.latent_width ||
        !std::isfinite(config.shift) || config.shift <= 0.0 || config.shift > 1000.0)
        throw std::invalid_argument("AuraFlow bundle geometry or scheduler shift is invalid");
    return config;
}

Pipeline::Pipeline(const ModuleLoader& load, Tokenizer tokenizer, Dimensions dimensions)
    : dims_(dimensions),
      latent_shape_{1, dims_.latent_channels, dims_.latent_height, dims_.latent_width},
      embedding_shape_{1, dims_.text_length, dims_.context_width},
      latent_elements_(static_cast<std::size_t>(dims_.latent_channels * dims_.latent_height *
                                                dims_.latent_width)),
      tokenizer_(std::move(tokenizer)), encoder_(load("text_encoder.plan")),
      denoiser_(load("transformer.plan")), decoder_(load("vae_decoder.plan")) {
    validate_tensor(*encoder_, "input_ids", {1, dims_.text_length}, DType::kInt32, true);
    validate_tensor(*encoder_, "attention_mask", {1, dims_.text_length}, DType::kInt32, true);
    validate_tensor(*encoder_, "text_embeddings", embedding_shape_, DType::kFloat32, false);
    batched_cfg_ = denoiser_->has_input("latents") && denoiser_->input_is_dynamic("latents");
    validate_batch_tensor(*denoiser_, "text_embeddings", {dims_.text_length, dims_.context_width},
                          DType::kFloat32, true, batched_cfg_);
    validate_batch_tensor(*denoiser_, "latents",
                          {dims_.latent_channels, dims_.latent_height, dims_.latent_width},
                          DType::kFloat32, true, batched_cfg_);
    validate_tensor(*denoiser_, "timestep", {1, 1, 1}, DType::kFloat32, true);
    validate_batch_tensor(*denoiser_, "noise_prediction",
                          {dims_.latent_channels, dims_.latent_height, dims_.latent_width},
                          DType::kFloat32, false, batched_cfg_);
    validate_tensor(*decoder_, "latents", latent_shape_, DType::kFloat32, true);
    validate_tensor(*decoder_, "image", {1, 3, dims_.height, dims_.width}, DType::kFloat32, false);

    using internal::ConfigKind;
    using internal::ConfigValue;
    fields_ = {
        {"negative_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
         "Negative prompt for guidance"},
        {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{50}},
         "Flow-matching Euler steps (1 to 1000)"},
        {"guidance_scale", ConfigKind::F64, ConfigValue{3.5}, "Classifier-free guidance scale"},
        {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}},
         "Seed used when initial latents are omitted"},
        {"height", ConfigKind::I64, ConfigValue{dims_.height}, "Image height fixed by the bundle"},
        {"width", ConfigKind::I64, ConfigValue{dims_.width}, "Image width fixed by the bundle"},
    };
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields_.data(), fields_.size()})};
}

std::vector<float> Pipeline::encode(TokenizedPrompt& prompt) {
    const TensorMap input{
        {"input_ids", {prompt.ids.data(), {1, dims_.text_length}, DType::kInt32}},
        {"attention_mask", {prompt.mask.data(), {1, dims_.text_length}, DType::kInt32}},
    };
    return copy_output(encoder_->forward(input), "text_embeddings",
                       static_cast<std::size_t>(dims_.text_length * dims_.context_width));
}

std::vector<float> Pipeline::denoise(std::vector<float>& latent, std::vector<float>& embedding,
                                     float timestep) {
    const TensorMap input{
        {"latents", {latent.data(), latent_shape_, DType::kFloat32}},
        {"text_embeddings", {embedding.data(), embedding_shape_, DType::kFloat32}},
        {"timestep", {&timestep, {1, 1, 1}, DType::kFloat32}},
    };
    return copy_output(denoiser_->forward(input), "noise_prediction", latent_elements_);
}

std::vector<float> Pipeline::denoise_cfg(std::vector<float>& latent,
                                         std::vector<float>& batched_embedding, float timestep) {
    std::vector<float> paired_latent;
    paired_latent.reserve(2 * latent_elements_);
    paired_latent.insert(paired_latent.end(), latent.begin(), latent.end());
    paired_latent.insert(paired_latent.end(), latent.begin(), latent.end());
    const TensorMap input{
        {"latents",
         {paired_latent.data(),
          {2, dims_.latent_channels, dims_.latent_height, dims_.latent_width},
          DType::kFloat32}},
        {"text_embeddings",
         {batched_embedding.data(), {2, dims_.text_length, dims_.context_width}, DType::kFloat32}},
        {"timestep", {&timestep, {1, 1, 1}, DType::kFloat32}},
    };
    return copy_output(denoiser_->forward(input), "noise_prediction", 2 * latent_elements_);
}

internal::ImageResult Pipeline::decode(std::vector<float>& latent) {
    const auto plane = static_cast<std::size_t>(dims_.height * dims_.width);
    const TensorMap input{{"latents", {latent.data(), latent_shape_, DType::kFloat32}}};
    const auto image = copy_output(decoder_->forward(input), "image", 3 * plane);
    internal::ImageResult result;
    result.pixels.resize(3 * plane);
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = image[channel * plane + pixel];
            if (!std::isfinite(value))
                throw std::runtime_error("AuraFlow decoder returned a non-finite pixel");
            result.pixels[3 * pixel + channel] = std::clamp(value * 0.5F + 0.5F, 0.0F, 1.0F);
        }
    }
    result.height = static_cast<std::int32_t>(dims_.height);
    result.width = static_cast<std::int32_t>(dims_.width);
    result.channels = 3;
    result.num_frames = 1;
    return result;
}

internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<std::uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > 100)
        throw internal::ConfigError("AuraFlow sampling options are out of range");
    if (*internal::config_get<std::int64_t>(config, fields, "height") != dims_.height ||
        *internal::config_get<std::int64_t>(config, fields, "width") != dims_.width)
        throw internal::ConfigError("AuraFlow image dimensions are fixed by the bundle");

    std::vector<float> latent;
    if (request.initial_latents.empty()) {
        latent = initial_noise(static_cast<std::uint32_t>(seed), latent_elements_);
    } else {
        if (request.initial_latents.size() != latent_elements_ ||
            !std::all_of(request.initial_latents.begin(), request.initial_latents.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument(
                "AuraFlow initial latents must be finite NCHW tensors matching the bundle");
        latent.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    const auto text_length = static_cast<std::size_t>(dims_.text_length);
    auto positive_tokens = tokenizer_.encode(request.prompt, text_length);
    TokenizedPrompt negative_tokens;
    if (guidance > 1.0)
        negative_tokens = tokenizer_.encode(
            *internal::config_get<std::string_view>(config, fields, "negative_prompt"),
            text_length);

    std::lock_guard lock(mutex_);
    auto positive = encode(positive_tokens);
    std::vector<float> negative;
    std::vector<float> batched_embedding;
    const bool use_batched_cfg = !negative_tokens.ids.empty() && batched_cfg_;
    if (!negative_tokens.ids.empty()) {
        negative = encode(negative_tokens);
        if (use_batched_cfg) {
            batched_embedding.reserve(positive.size() + negative.size());
            batched_embedding.insert(batched_embedding.end(), positive.begin(), positive.end());
            batched_embedding.insert(batched_embedding.end(), negative.begin(), negative.end());
        }
    }
    const auto sigmas = flow_match_sigmas(static_cast<int>(steps), dims_.shift);
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        const float timestep = sigmas[step] * 1000.0F / 1000.0F;
        std::vector<float> velocity;
        if (use_batched_cfg) {
            auto paired = denoise_cfg(latent, batched_embedding, timestep);
            velocity.assign(paired.begin(), paired.begin() + latent_elements_);
            std::vector<float> uncond(paired.begin() + latent_elements_, paired.end());
            guide(velocity, uncond, static_cast<float>(guidance));
        } else {
            velocity = denoise(latent, positive, timestep);
            if (!negative.empty())
                guide(velocity, denoise(latent, negative, timestep), static_cast<float>(guidance));
        }
        euler_step(latent, velocity, sigmas[step + 1] - sigmas[step]);
    }
    return decode(latent);
}

} // namespace trtmc::aura_flow
