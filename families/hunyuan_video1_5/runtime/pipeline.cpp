/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace trtmc::hunyuan_video1_5 {
namespace {

using Shape = std::vector<std::int64_t>;
using internal::ConfigError;
using internal::ConfigField;
using internal::ConfigKind;

void require_io_counts(const ITrtModule& engine, std::size_t inputs, std::size_t outputs,
                       const char* name) {
    if (engine.input_info().size() != inputs || engine.output_info().size() != outputs)
        throw std::invalid_argument(std::string("HunyuanVideo 1.5 unexpected binding count in ") +
                                    name);
}

void require_tensor(const ITrtModule& engine, bool input, const std::string& name,
                    const Shape& shape, DType type = DType::kFloat32) {
    if (!(input ? engine.has_input(name) : engine.has_output(name)) ||
        engine.tensor_shape(name) != shape || engine.tensor_dtype(name) != type)
        throw std::invalid_argument("HunyuanVideo 1.5 bundle tensor contract mismatch for " + name);
}

std::vector<float> read_output(const TensorMap& tensors, const char* name, const Shape& shape) {
    const auto& tensor = tensors.at(name);
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 || tensor.shape != shape)
        throw std::runtime_error(std::string("Invalid HunyuanVideo 1.5 output ") + name);
    const auto* values = static_cast<const float*>(tensor.data);
    return {values, values + tensor.numel()};
}

float bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if (std::isfinite(value)) {
        bits += 0x7fffU + ((bits >> 16) & 1U);
        bits &= 0xffff0000U;
    }
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}

std::size_t element_count(const Shape& shape) {
    std::size_t total = 1;
    for (auto dim : shape)
        total *= static_cast<std::size_t>(dim);
    return total;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

} // namespace

Pipeline::Pipeline(Engines engines, RuntimeConfig config, Tokenizer tokenizer)
    : engines_(std::move(engines)), config_(config), tokenizer_(std::move(tokenizer)),
      latent_shape_{1, config.latent_channels, (config.num_frames - 1) / config.temporal_factor + 1,
                    config.height / config.spatial_factor, config.width / config.spatial_factor} {
    const auto length = config_.text_tokens;
    const auto text_width = config_.text_width;
    const auto glyph_tokens = config_.glyph_tokens;
    const auto glyph_width = config_.glyph_width;

    require_io_counts(*engines_.text, 1, 1, "text.plan");
    require_tensor(*engines_.text, true, "input_ids", {kPrefixTokens + length}, DType::kInt32);
    require_tensor(*engines_.text, false, "text_hidden", {length, text_width});

    require_io_counts(*engines_.glyph, 2, 1, "glyph.plan");
    require_tensor(*engines_.glyph, true, "input_ids", {glyph_tokens}, DType::kInt32);
    require_tensor(*engines_.glyph, true, "attention_bias", {1, 1, 1, glyph_tokens});
    require_tensor(*engines_.glyph, false, "glyph_hidden", {glyph_tokens, glyph_width});

    require_io_counts(*engines_.denoiser, 6, 1, "denoiser.plan");
    require_tensor(*engines_.denoiser, true, "latents", latent_shape_);
    require_tensor(*engines_.denoiser, true, "timestep", {1, 1});
    require_tensor(*engines_.denoiser, true, "text", {length, text_width});
    require_tensor(*engines_.denoiser, true, "glyph", {glyph_tokens, glyph_width});
    require_tensor(*engines_.denoiser, true, "text_mask", {length});
    require_tensor(*engines_.denoiser, true, "glyph_mask", {glyph_tokens});
    require_tensor(*engines_.denoiser, false, "noise", latent_shape_);

    require_io_counts(*engines_.vae, 1, 1, "vae.plan");
    require_tensor(*engines_.vae, true, "latents", latent_shape_);
    require_tensor(*engines_.vae, false, "frames",
                   {config.num_frames, config.height, config.width, 3});

    fields_ = {
        {"seed", ConfigKind::I64, std::int64_t{0}, "Gaussian latent seed"},
        {"num_steps", ConfigKind::I64, std::int64_t{50}, "Flow-match Euler denoising steps"},
        {"negative_prompt", ConfigKind::String, std::string_view{}, "Negative prompt for CFG"},
        {"guidance_scale", ConfigKind::F64, static_cast<double>(config_.guider.scale),
         "Classifier-free guidance scale (1.0 disables guidance)"},
        {"fps", ConfigKind::F64, 15.0, "Output frame rate for presentation timestamps"},
        {"height", ConfigKind::I64, config.height, "Video height fixed by the bundle"},
        {"width", ConfigKind::I64, config.width, "Video width fixed by the bundle"},
        {"num_frames", ConfigKind::I64, config.num_frames, "Video frame count fixed by the bundle"},
    };
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields_.data(), fields_.size()})};
}

Pipeline::Condition Pipeline::encode(std::string_view prompt) {
    auto text = tokenizer_.text(prompt, static_cast<std::size_t>(config_.text_tokens));
    auto glyph = tokenizer_.glyph(prompt);
    auto hidden = read_output(
        engines_.text->forward(
            {{"input_ids",
              Tensor{text.ids.data(), {kPrefixTokens + config_.text_tokens}, DType::kInt32}}}),
        "text_hidden", {config_.text_tokens, config_.text_width});
    if (!std::all_of(hidden.begin(), hidden.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("HunyuanVideo 1.5 text encoder produced nonfinite values");
    std::vector<float> rendered(static_cast<std::size_t>(config_.glyph_tokens) *
                                    static_cast<std::size_t>(config_.glyph_width),
                                0.0F);
    if (!glyph.ids.empty()) {
        auto bias = glyph.mask;
        for (auto& value : bias)
            value = value == 1.0F ? 0.0F : -1.0e9F;
        rendered = read_output(
            engines_.glyph->forward({
                {"input_ids", Tensor{glyph.ids.data(), {config_.glyph_tokens}, DType::kInt32}},
                {"attention_bias",
                 Tensor{bias.data(), {1, 1, 1, config_.glyph_tokens}, DType::kFloat32}},
            }),
            "glyph_hidden", {config_.glyph_tokens, config_.glyph_width});
        if (!std::all_of(rendered.begin(), rendered.end(),
                         [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("HunyuanVideo 1.5 glyph encoder produced nonfinite values");
    }
    return {std::move(hidden), std::move(rendered), std::move(text.mask), std::move(glyph.mask)};
}

std::vector<float> Pipeline::predict(std::vector<float>& latent, Condition& condition, float time) {
    const auto length = config_.text_tokens;
    const auto glyph_tokens = config_.glyph_tokens;
    auto result = engines_.denoiser->forward({
        {"latents", Tensor{latent.data(), latent_shape_, DType::kFloat32}},
        {"timestep", Tensor{&time, {1, 1}, DType::kFloat32}},
        {"text", Tensor{condition.text.data(), {length, config_.text_width}, DType::kFloat32}},
        {"glyph",
         Tensor{condition.glyph.data(), {glyph_tokens, config_.glyph_width}, DType::kFloat32}},
        {"text_mask", Tensor{condition.text_mask.data(), {length}, DType::kFloat32}},
        {"glyph_mask", Tensor{condition.glyph_mask.data(), {glyph_tokens}, DType::kFloat32}},
    });
    return read_output(result, "noise", latent_shape_);
}

internal::VideoResult Pipeline::run(const internal::TextToVideoRequest& request,
                                    internal::ConfigView values) {
    const auto setup_start = std::chrono::steady_clock::now();
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, values);

    const auto seed = *internal::config_get<std::int64_t>(values, fields, "seed");
    const auto steps = *internal::config_get<std::int64_t>(values, fields, "num_steps");
    const auto height = *internal::config_get<std::int64_t>(values, fields, "height");
    const auto width = *internal::config_get<std::int64_t>(values, fields, "width");
    const auto num_frames = *internal::config_get<std::int64_t>(values, fields, "num_frames");
    const auto negative =
        *internal::config_get<std::string_view>(values, fields, "negative_prompt");
    const auto scale = *internal::config_get<double>(values, fields, "guidance_scale");
    const auto fps = *internal::config_get<double>(values, fields, "fps");

    if (seed < 0 || steps < 1 || steps > 1000 || height != config_.height ||
        width != config_.width || num_frames != config_.num_frames)
        throw ConfigError(
            "HunyuanVideo 1.5 requires bundle geometry, nonnegative seed, and 1..1000 steps");
    if (!std::isfinite(scale) || scale < 0.0 || scale > std::numeric_limits<float>::max())
        throw ConfigError("HunyuanVideo 1.5 guidance_scale must be finite and nonnegative");
    if (!std::isfinite(fps) || !(fps > 0.0 && fps <= 240.0) ||
        !std::isfinite(static_cast<double>(num_frames - 1) / fps))
        throw ConfigError("HunyuanVideo 1.5 fps must yield finite timestamps within (0, 240]");
    if (request.prompt.size() > 8192 || negative.size() > 8192)
        throw ConfigError("HunyuanVideo 1.5 prompts must fit within 8192 UTF-8 bytes");

    const auto total = element_count(latent_shape_);
    std::vector<float> latent(total);
    if (request.initial_latents.empty()) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        std::normal_distribution<float> normal;
        for (auto& value : latent)
            value = bf16(normal(rng));
    } else {
        if (request.initial_latents.size() != total)
            throw ConfigError(
                "HunyuanVideo 1.5 initial_latents must match the bundle's CTHW latent grid");
        std::transform(request.initial_latents.begin(), request.initial_latents.end(),
                       latent.begin(), bf16);
        if (!std::all_of(latent.begin(), latent.end(), [](float v) { return std::isfinite(v); }))
            throw ConfigError("HunyuanVideo 1.5 initial_latents must be finite at BF16 precision");
    }

    const auto sigmas = flow_match_sigmas(static_cast<int>(steps), config_.scheduler_shift);

    const double setup_ms = elapsed_ms(setup_start);
    const auto infer_start = std::chrono::steady_clock::now();

    const std::lock_guard lock(mutex_);
    auto positive = encode(request.prompt);
    const bool guided = guidance_enabled(scale);
    auto unconditional = guided ? encode(negative) : Condition{};

    for (int i = 0; i < steps; ++i) {
        const float t = sigmas[static_cast<std::size_t>(i)] * config_.train_timesteps;
        auto noise = predict(latent, positive, t);
        if (guided)
            apply_cfg(scale, noise, predict(latent, unconditional, t));
        const double dt = static_cast<double>(sigmas[static_cast<std::size_t>(i + 1)]) -
                          static_cast<double>(sigmas[static_cast<std::size_t>(i)]);
        for (std::size_t j = 0; j < total; ++j) {
            const float prediction = bf16(noise[j]);
            const double updated =
                static_cast<double>(latent[j]) + dt * static_cast<double>(prediction);
            const float next_val = bf16(static_cast<float>(updated));
            if (!std::isfinite(prediction) || !std::isfinite(next_val))
                throw std::runtime_error("Nonfinite HunyuanVideo 1.5 denoising step");
            latent[j] = next_val;
        }
    }

    const auto& decoded =
        engines_.vae->forward({{"latents", Tensor{latent.data(), latent_shape_, DType::kFloat32}}});
    internal::VideoResult result;
    result.frames.pixels = read_output(decoded, "frames", {num_frames, height, width, 3});
    for (float pixel : result.frames.pixels) {
        if (!std::isfinite(pixel) || pixel < 0.0F || pixel > 1.0F)
            throw std::runtime_error(
                "HunyuanVideo 1.5 VAE returned nonfinite or out-of-range pixel values");
    }
    result.frames.num_frames = static_cast<int>(num_frames);
    result.frames.height = static_cast<int>(height);
    result.frames.width = static_cast<int>(width);
    result.frames.channels = 3;
    result.timestamps_seconds.resize(static_cast<std::size_t>(num_frames));
    for (std::int64_t frame = 0; frame < num_frames; ++frame)
        result.timestamps_seconds[static_cast<std::size_t>(frame)] =
            static_cast<double>(frame) / fps;
    result.conditioned_prefix_frames = 0;
    result.setup_ms = setup_ms;
    result.inference_ms = elapsed_ms(infer_start);
    return result;
}

} // namespace trtmc::hunyuan_video1_5
