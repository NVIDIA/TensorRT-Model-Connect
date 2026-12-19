/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina2/runtime/pipeline.h"

#include "families/lumina2/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::lumina2 {
namespace {

std::int64_t extent(const nlohmann::json& root, const char* key, std::int64_t limit) {
    const auto& entry = root.at(key);
    if (!entry.is_number_integer())
        throw std::invalid_argument(std::string("Lumina 2 expected an integer for ") + key);
    if (entry.is_number_unsigned() &&
        entry.get<std::uint64_t>() > static_cast<std::uint64_t>(limit))
        throw std::invalid_argument(std::string("Lumina 2 invalid dimension: ") + key);
    const auto value = entry.get<std::int64_t>();
    if (value < 1 || value > limit)
        throw std::invalid_argument(std::string("Lumina 2 invalid dimension: ") + key);
    return value;
}

void validate_tensor(const ITrtModule& module, const char* name,
                     const std::vector<std::int64_t>& shape, DType dtype, bool input) {
    const bool present = input ? module.has_input(name) : module.has_output(name);
    if (!present || module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("Lumina 2 engine tensor contract mismatch: ") +
                                    name);
}

std::vector<float> copy_output(const TensorMap& output, const char* name, std::size_t size) {
    const auto& tensor = output.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.numel() != size)
        throw std::runtime_error(std::string("Lumina 2 engine returned an invalid tensor: ") +
                                 name);
    const auto* start = static_cast<const float*>(tensor.data);
    return {start, start + size};
}

} // namespace

Dimensions parse_dimensions(std::string_view json) {
    if (json.size() > 4096 || json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("invalid Lumina 2 runtime JSON");
    const auto root = nlohmann::json::parse(json);
    const Dimensions config{
        extent(root, "height", 1024),
        extent(root, "width", 1024),
        extent(root, "text_length", 256),
    };
    if (config.height % 16 != 0 || config.width % 16 != 0)
        throw std::invalid_argument("Lumina 2 image sides must be multiples of 16");
    return config;
}

Pipeline::Pipeline(const ModuleLoader& load, Tokenizer tokenizer, Dimensions dimensions)
    : dims_(dimensions), latent_shape_{1, 16, dims_.height / 8, dims_.width / 8},
      embedding_shape_{1, dims_.text_length, 2304},
      latent_elements_(static_cast<std::size_t>(16 * latent_shape_[2] * latent_shape_[3])),
      tokenizer_(std::move(tokenizer)), encoder_(load("text_encoder.plan")),
      denoiser_(load("transformer.plan")), decoder_(load("vae_decoder.plan")) {
    validate_tensor(*encoder_, "input_ids", {1, dims_.text_length}, DType::kInt32, true);
    validate_tensor(*encoder_, "text_embeddings", embedding_shape_, DType::kFloat32, false);
    validate_tensor(*denoiser_, "text_embeddings", embedding_shape_, DType::kFloat32, true);
    validate_tensor(*denoiser_, "latents", latent_shape_, DType::kFloat32, true);
    validate_tensor(*denoiser_, "timestep", {1, 1, 1}, DType::kFloat32, true);
    validate_tensor(*denoiser_, "caption_length", {1}, DType::kInt32, true);
    validate_tensor(*denoiser_, "noise_prediction", latent_shape_, DType::kFloat32, false);
    validate_tensor(*decoder_, "latents", latent_shape_, DType::kFloat32, true);
    validate_tensor(*decoder_, "image", {1, 3, dims_.height, dims_.width}, DType::kFloat32, false);

    using internal::ConfigKind;
    using internal::ConfigValue;
    fields_ = {
        {"negative_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
         "Negative prompt for guidance"},
        {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{30}},
         "Flow-matching Euler steps (1 to 1000)"},
        {"guidance_scale", ConfigKind::F64, ConfigValue{4.0}, "Classifier-free guidance scale"},
        {"cfg_trunc_ratio", ConfigKind::F64, ConfigValue{1.0}, "Fraction of steps using guidance"},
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
    };
    return copy_output(encoder_->forward(input), "text_embeddings",
                       static_cast<std::size_t>(dims_.text_length * embedding_shape_.back()));
}

std::vector<float> Pipeline::denoise(std::vector<float>& latent, std::vector<float>& embedding,
                                     std::int32_t caption_length, float timestep) {
    const TensorMap input{
        {"latents", {latent.data(), latent_shape_, DType::kFloat32}},
        {"text_embeddings", {embedding.data(), embedding_shape_, DType::kFloat32}},
        {"timestep", {&timestep, {1, 1, 1}, DType::kFloat32}},
        {"caption_length", {&caption_length, {1}, DType::kInt32}},
    };
    return copy_output(denoiser_->forward(input), "noise_prediction", latent_elements_);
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
                throw std::runtime_error("Lumina 2 decoder returned a non-finite pixel");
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
    const auto cfg_ratio = *internal::config_get<double>(config, fields, "cfg_trunc_ratio");
    if (!std::isfinite(cfg_ratio) || cfg_ratio < 0 || cfg_ratio > 1)
        throw internal::ConfigError("Lumina 2 guidance truncation ratio must be in [0, 1]");
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<std::uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > 100)
        throw internal::ConfigError("Lumina 2 sampling options are out of range");
    if (*internal::config_get<std::int64_t>(config, fields, "height") != dims_.height ||
        *internal::config_get<std::int64_t>(config, fields, "width") != dims_.width)
        throw internal::ConfigError("Lumina 2 image dimensions are fixed by the bundle");

    std::vector<float> latent;
    if (request.initial_latents.empty()) {
        latent = initial_noise(static_cast<std::uint32_t>(seed), latent_elements_);
    } else {
        if (request.initial_latents.size() != latent_elements_ ||
            !std::all_of(request.initial_latents.begin(), request.initial_latents.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument(
                "Lumina 2 initial latents must be finite NCHW tensors matching the bundle");
        latent.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    const auto text_length = static_cast<std::size_t>(dims_.text_length);
    constexpr std::string_view prefix =
        "You are an assistant designed to generate superior images with the superior degree "
        "of image-text alignment based on textual prompts or user prompts. <Prompt Start> ";
    if (request.prompt.size() > 65536 - prefix.size())
        throw std::invalid_argument("Lumina 2 prompt exceeds the byte limit");
    std::string positive_prompt(prefix);
    positive_prompt.append(request.prompt);
    auto positive_tokens = tokenizer_.encode(positive_prompt, text_length);
    TokenizedPrompt negative_tokens;
    if (guidance > 1.0 && 1.0 / static_cast<double>(steps) <= cfg_ratio)
        negative_tokens = tokenizer_.encode(
            *internal::config_get<std::string_view>(config, fields, "negative_prompt"),
            text_length);

    std::lock_guard lock(mutex_);
    auto positive = encode(positive_tokens);
    std::vector<float> negative;
    if (!negative_tokens.ids.empty())
        negative = encode(negative_tokens);
    const auto sigmas = flow_match_sigmas(static_cast<int>(steps), 6.0);
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        const float timestep = 1.0F - (sigmas[step] * 1000.0F) / 1000.0F;
        auto velocity = denoise(latent, positive, positive_tokens.length, timestep);
        if (!negative.empty() &&
            static_cast<double>(step + 1) / static_cast<double>(steps) <= cfg_ratio)
            guide(velocity, denoise(latent, negative, negative_tokens.length, timestep),
                  static_cast<float>(guidance), static_cast<std::size_t>(latent_shape_[3]));
        euler_step(latent, velocity, sigmas[step] - sigmas[step + 1]);
    }
    return decode(latent);
}

} // namespace trtmc::lumina2
