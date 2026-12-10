/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_image/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace trtmc::hunyuan_image {
namespace {

using Shape = std::vector<std::int64_t>;
using internal::ConfigError;
using internal::ConfigField;
using internal::ConfigKind;

void require_tensor(const ITrtModule& engine, bool input, const std::string& name,
                    const Shape& shape, DType type = DType::kFloat32) {
    if (!(input ? engine.has_input(name) : engine.has_output(name)) ||
        engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != type)
        throw std::invalid_argument("HunyuanImage bundle tensor contract mismatch for " + name);
}

std::vector<float> output(const TensorMap& tensors, const char* name, const Shape& shape) {
    const auto& tensor = tensors.at(name);
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 || tensor.shape != shape)
        throw std::runtime_error(std::string("Invalid HunyuanImage output ") + name);
    const auto* values = static_cast<const float*>(tensor.data);
    return {values, values + tensor.numel()};
}

float bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (std::isfinite(value)) {
        bits += 0x7fffU + ((bits >> 16) & 1U);
        bits &= 0xffff0000U;
    }
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}

std::size_t count(const Shape& shape) {
    std::size_t total = 1;
    for (auto dim : shape)
        total *= static_cast<std::size_t>(dim);
    return total;
}

} // namespace

Pipeline::Pipeline(Engines engines, RuntimeConfig config, Tokenizer tokenizer)
    : engines_(std::move(engines)), config_(config), tokenizer_(std::move(tokenizer)),
      latent_shape_{1, config.latent_channels, config.height / config.factor,
                    config.width / config.factor} {
    const auto length = config_.text_tokens;
    const auto text_width = config_.text_width;
    const auto glyph_width = config_.glyph_width;
    require_tensor(*engines_.text, true, "input_ids", {kPrefixTokens + length}, DType::kInt32);
    require_tensor(*engines_.text, false, "text_hidden", {length, text_width});
    require_tensor(*engines_.glyph, true, "input_ids", {kGlyphTokens}, DType::kInt32);
    require_tensor(*engines_.glyph, true, "attention_bias", {1, 1, 1, kGlyphTokens});
    require_tensor(*engines_.glyph, false, "glyph_hidden", {kGlyphTokens, glyph_width});

    require_tensor(*engines_.denoiser, true, "latents", latent_shape_);
    require_tensor(*engines_.denoiser, true, "timestep", {1, 1});
    require_tensor(*engines_.denoiser, true, "text", {length, text_width});
    require_tensor(*engines_.denoiser, true, "glyph", {kGlyphTokens, glyph_width});
    require_tensor(*engines_.denoiser, true, "text_mask", {length});
    require_tensor(*engines_.denoiser, true, "glyph_mask", {kGlyphTokens});
    require_tensor(*engines_.denoiser, false, "noise", latent_shape_);

    require_tensor(*engines_.vae, true, "latents", latent_shape_);
    require_tensor(*engines_.vae, false, "pixels", {1, config.height, config.width, 3});

    fields_ = {
        {"seed", ConfigKind::I64, std::int64_t{0}, "Gaussian latent seed"},
        {"num_steps", ConfigKind::I64, std::int64_t{50}, "Flow-match Euler steps"},
        {"negative_prompt", ConfigKind::String, std::string_view{}, "Negative prompt for guidance"},
        {"guidance_scale", ConfigKind::F64, std::nullopt,
         "Initial CFG scale. Use 1 to disable guidance"},
        {"height", ConfigKind::I64, config.height, "Image height fixed by the bundle"},
        {"width", ConfigKind::I64, config.width, "Image width fixed by the bundle"},
    };
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields_.data(), fields_.size()})};
}

Pipeline::Condition Pipeline::encode(std::string_view prompt) {
    auto text = tokenizer_.text(prompt, config_.text_tokens);
    auto glyph = tokenizer_.glyph(prompt);
    auto hidden = output(
        engines_.text->forward(
            {{"input_ids",
              Tensor{text.ids.data(), {kPrefixTokens + config_.text_tokens}, DType::kInt32}}}),
        "text_hidden", {config_.text_tokens, config_.text_width});
    std::vector<float> rendered(kGlyphTokens * config_.glyph_width);
    if (!glyph.ids.empty()) {
        auto bias = glyph.mask;
        for (auto& value : bias)
            value = value == 1.0F ? 0.0F : -1.0e9F;
        rendered = output(
            engines_.glyph->forward({
                {"input_ids", Tensor{glyph.ids.data(), {kGlyphTokens}, DType::kInt32}},
                {"attention_bias", Tensor{bias.data(), {1, 1, 1, kGlyphTokens}, DType::kFloat32}},
            }),
            "glyph_hidden", {kGlyphTokens, config_.glyph_width});
    }
    return {std::move(hidden), std::move(rendered), std::move(text.mask), std::move(glyph.mask),
            !glyph.ids.empty()};
}

std::vector<float> Pipeline::predict(std::vector<float>& latent, Condition& condition, float time) {
    const auto length = config_.text_tokens;
    auto result = engines_.denoiser->forward({
        {"latents", Tensor{latent.data(), latent_shape_, DType::kFloat32}},
        {"timestep", Tensor{&time, {1, 1}, DType::kFloat32}},
        {"text", Tensor{condition.text.data(), {length, config_.text_width}, DType::kFloat32}},
        {"glyph",
         Tensor{condition.glyph.data(), {kGlyphTokens, config_.glyph_width}, DType::kFloat32}},
        {"text_mask", Tensor{condition.text_mask.data(), {length}, DType::kFloat32}},
        {"glyph_mask", Tensor{condition.glyph_mask.data(), {kGlyphTokens}, DType::kFloat32}},
    });
    return output(result, "noise", latent_shape_);
}

ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView values) {
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, values);
    const auto seed = *internal::config_get<std::int64_t>(values, fields, "seed");
    const auto steps = *internal::config_get<std::int64_t>(values, fields, "num_steps");
    const auto height = *internal::config_get<std::int64_t>(values, fields, "height");
    const auto width = *internal::config_get<std::int64_t>(values, fields, "width");
    const auto negative =
        *internal::config_get<std::string_view>(values, fields, "negative_prompt");
    const auto scale = internal::config_get<double>(values, fields, "guidance_scale");
    if (seed < 0 || steps < 1 || steps > 1000 || height != config_.height || width != config_.width)
        throw ConfigError(
            "HunyuanImage needs the bundle geometry, nonnegative seed and 1..1000 steps");
    if (scale &&
        (!std::isfinite(*scale) || *scale < 0 || *scale > std::numeric_limits<float>::max()))
        throw ConfigError("HunyuanImage guidance_scale must be finite and nonnegative");
    if (request.prompt.size() > 8192 || negative.size() > 8192)
        throw ConfigError("HunyuanImage prompts must fit within 8192 UTF-8 bytes");

    const auto total = count(latent_shape_);
    std::vector<float> latent(total);
    if (request.initial_latents.empty()) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        std::normal_distribution<float> normal;
        for (auto& value : latent)
            value = bf16(normal(rng));
    } else {
        if (request.initial_latents.size() != total)
            throw ConfigError(
                "HunyuanImage initial latents must match the bundle's CHW latent grid");
        std::transform(request.initial_latents.begin(), request.initial_latents.end(),
                       latent.begin(), bf16);
        if (!std::all_of(latent.begin(), latent.end(), [](float v) { return std::isfinite(v); }))
            throw ConfigError("HunyuanImage initial latents must be finite at BF16 precision");
    }

    const std::lock_guard lock(mutex_);
    auto positive = encode(request.prompt);
    auto config = positive.use_glyph ? config_.ocr_guider : config_.guider;
    if (scale)
        config.scale = static_cast<float>(*scale);
    const bool guided = config.scale != 1.0F;
    auto unconditional = guided ? encode(negative) : Condition{};
    Guidance guidance(config);
    const auto sigmas = flow_match_sigmas(static_cast<int>(steps), config_.scheduler_shift);
    for (int i = 0; i < steps; ++i) {
        const auto t = sigmas[i] * config_.train_timesteps;
        auto noise = predict(latent, positive, t);
        if (guided)
            guidance.apply(i, noise, predict(latent, unconditional, t));
        const auto dt = sigmas[i + 1] - sigmas[i];
        for (std::size_t j = 0; j < total; ++j) {
            const float prediction = bf16(noise[j]);
            latent[j] = bf16(latent[j] + dt * prediction);
            if (!std::isfinite(prediction) || !std::isfinite(latent[j]))
                throw std::runtime_error("Nonfinite HunyuanImage denoising step");
        }
    }
    const auto& pixels =
        engines_.vae->forward({{"latents", Tensor{latent.data(), latent_shape_, DType::kFloat32}}});
    ImageResult result;
    result.pixels = output(pixels, "pixels", {1, height, width, 3});
    result.height = static_cast<int>(height);
    result.width = static_cast<int>(width);
    result.channels = 3;
    return result;
}

} // namespace trtmc::hunyuan_image
