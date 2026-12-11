/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mochi/runtime/pipeline.h"

#include "families/mochi/runtime/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace trtmc::mochi {
namespace {

using internal::ConfigError;
using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigValue;

constexpr std::int64_t kTextLength = 256;
constexpr std::int64_t kTextWidth = 4096;
constexpr const char* kText = "text_encoder.plan";
constexpr const char* kDenoiser = "transformer.plan";
constexpr const char* kDecoder = "vae_decoder.plan";

std::size_t numel(const std::vector<std::int64_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                           std::multiplies<std::size_t>{});
}

void check_tensor(const ITrtModule& plan, const std::string& name,
                  const std::vector<std::int64_t>& shape, DType dtype, bool input) {
    if (!(input ? plan.has_input(name) : plan.has_output(name)) ||
        plan.tensor_shape(name) != shape || plan.tensor_dtype(name) != dtype)
        throw std::runtime_error("Mochi TensorRT shape or dtype mismatch: " + name);
}

std::vector<float> output_values(const TensorMap& outputs, const std::string& name,
                                 const std::vector<std::int64_t>& shape) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != DType::kFloat32 || it->second.shape != shape ||
        it->second.data == nullptr)
        throw std::runtime_error("Mochi engine output contract mismatch: " + name);
    const auto* first = static_cast<const float*>(it->second.data);
    const auto* last = first + numel(shape);
    if (!std::all_of(first, last, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Mochi engine returned a non-finite value: " + name);
    return {first, last};
}

} // namespace

void Profile::validate() const {
    const auto valid_side = [](std::int32_t value) {
        return value >= 64 && value <= 848 && value % 16 == 0;
    };
    if (!valid_side(height) || !valid_side(width) || frames < 1 || frames > 85 ||
        (frames - 1) % 6 != 0 || (height / 16) * (width / 16) * ((frames - 1) / 6 + 1) > 25000)
        throw std::invalid_argument("invalid Mochi video bundle profile");
}

std::vector<std::int64_t> Profile::latent_shape() const {
    return {1, 12, (frames - 1) / 6 + 1, height / 8, width / 8};
}

std::vector<std::int64_t> Profile::frame_shape() const {
    return {1, 3, frames, height, width};
}

Pipeline::Pipeline(ModuleLoader loader, T5Tokenizer tokenizer, Profile profile)
    : loader_(std::move(loader)), tokenizer_(std::move(tokenizer)), profile_(profile) {
    profile_.validate();
    fields_ = {
        {"negative_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
         "Negative text for classifier-free guidance"},
        {"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{40}},
         "Flow denoising steps, 2 to 1000"},
        {"guidance_scale", ConfigKind::F64, ConfigValue{4.5}, "Classifier-free guidance scale"},
        {"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}},
         "Noise seed when initial latents are absent"},
        {"height", ConfigKind::I64, ConfigValue{std::int64_t{profile.height}},
         "Fixed video height"},
        {"width", ConfigKind::I64, ConfigValue{std::int64_t{profile.width}}, "Fixed video width"},
        {"num_frames", ConfigKind::I64, ConfigValue{std::int64_t{profile.frames}},
         "Fixed video frame count"},
        {"fps", ConfigKind::F64, ConfigValue{30.0}, "Presentation frame rate"},
    };
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields_.data(), fields_.size()})};
}

Pipeline::Settings Pipeline::resolve(internal::ConfigView config) const {
    const Span<const ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    const auto read_int = [&](std::string_view key) {
        return *internal::config_get<std::int64_t>(config, fields, key);
    };
    if (read_int("height") != profile_.height || read_int("width") != profile_.width ||
        read_int("num_frames") != profile_.frames)
        throw ConfigError("Mochi resolution and frame count are fixed by the bundle");
    const auto steps = read_int("num_steps");
    const auto seed = read_int("seed");
    const auto scale = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto fps = *internal::config_get<double>(config, fields, "fps");
    if (steps < 2 || steps > 1000 || seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw ConfigError("Mochi num_steps must be in [2, 1000] and seed must be a uint32");
    if (!std::isfinite(scale) || scale < 0 || scale > 100.0 || !std::isfinite(fps) || fps < 1e-6 ||
        fps > 240.0)
        throw ConfigError("Mochi guidance_scale must be in [0, 100] and fps in [1e-6, 240]");
    const auto negative =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");
    return {std::string(negative), static_cast<int>(steps), static_cast<float>(scale),
            static_cast<std::uint32_t>(seed), fps};
}

Pipeline::TokenizedPrompt Pipeline::tokenize(std::string_view prompt) const {
    std::size_t active = 0;
    auto ids = tokenizer_.encode_padded(prompt, kTextLength, active);
    std::vector<float> mask(kTextLength, 0.0F);
    std::fill_n(mask.begin(), active, 1.0F);
    return {std::move(ids), std::move(mask)};
}

Pipeline::Conditioning Pipeline::encode(ITrtModule& module, TokenizedPrompt prompt) const {
    const TensorMap inputs{
        {"input_ids", {prompt.ids.data(), {1, kTextLength}, DType::kInt32}},
        {"text_mask", {prompt.mask.data(), {1, kTextLength}, DType::kFloat32}},
    };
    auto embeddings =
        output_values(module.forward(inputs), "text_embeddings", {1, kTextLength, kTextWidth});
    return {std::move(embeddings), std::move(prompt.mask)};
}

std::vector<float> Pipeline::denoise(std::vector<float> sample, const Conditioning& positive,
                                     const Conditioning& negative, const Settings& settings) const {
    const auto shape = profile_.latent_shape();
    auto denoiser = loader_(kDenoiser);
    check_tensor(*denoiser, "latents", shape, DType::kFloat32, true);
    check_tensor(*denoiser, "text_embeddings", {1, kTextLength, kTextWidth}, DType::kFloat32, true);
    check_tensor(*denoiser, "text_mask", {1, kTextLength}, DType::kFloat32, true);
    check_tensor(*denoiser, "timestep", {1}, DType::kFloat32, true);
    check_tensor(*denoiser, "noise_pred", shape, DType::kFloat32, false);
    const auto sigmas = flow_sigmas(settings.steps);
    const auto predict = [&](const Conditioning& text, float time) {
        const TensorMap inputs{
            {"latents", {sample.data(), shape, DType::kFloat32}},
            {"text_embeddings",
             {const_cast<float*>(text.embeddings.data()),
              {1, kTextLength, kTextWidth},
              DType::kFloat32}},
            {"text_mask",
             {const_cast<float*>(text.mask.data()), {1, kTextLength}, DType::kFloat32}},
            {"timestep", {&time, {1}, DType::kFloat32}},
        };
        return output_values(denoiser->forward(inputs), "noise_pred", shape);
    };
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        const float time = sigmas[step] * 1000.0F;
        const auto conditional = predict(positive, time);
        const auto unconditional =
            negative.mask.empty() ? std::vector<float>{} : predict(negative, time);
        const float delta = sigmas[step + 1] - sigmas[step];
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const float prediction =
                unconditional.empty()
                    ? conditional[i]
                    : guided_prediction(conditional[i], unconditional[i], settings.guidance);
            sample[i] = flow_step(sample[i], prediction, delta);
        }
    }
    return sample;
}

ImageResult Pipeline::decode(std::vector<float>& sample) const {
    auto decoder = loader_(kDecoder);
    const auto shape = profile_.latent_shape();
    check_tensor(*decoder, "latents", shape, DType::kFloat32, true);
    check_tensor(*decoder, "frames", profile_.frame_shape(), DType::kFloat32, false);
    const TensorMap inputs{{"latents", {sample.data(), shape, DType::kFloat32}}};
    const auto cthw = output_values(decoder->forward(inputs), "frames", profile_.frame_shape());
    ImageResult result;
    result.height = profile_.height;
    result.width = profile_.width;
    result.num_frames = profile_.frames;
    result.pixels.resize(cthw.size());
    const std::size_t stride = cthw.size() / 3;
    for (std::size_t i = 0; i < stride; ++i)
        for (std::size_t c = 0; c < 3; ++c)
            result.pixels[3 * i + c] = std::clamp(cthw[c * stride + i] * 0.5F + 0.5F, 0.0F, 1.0F);
    return result;
}

internal::VideoResult Pipeline::run(const internal::TextToVideoRequest& request,
                                    internal::ConfigView config) {
    const auto settings = resolve(config);
    std::vector<float> sample(numel(profile_.latent_shape()));
    if (request.initial_latents.empty()) {
        std::mt19937 generator(settings.seed);
        std::normal_distribution<float> normal;
        for (auto& value : sample)
            value = bf16_round(normal(generator));
    } else {
        if (request.initial_latents.size() != sample.size())
            throw std::invalid_argument(
                "Mochi initial latents must have the fixed bundle's CTHW shape");
        std::transform(request.initial_latents.begin(), request.initial_latents.end(),
                       sample.begin(), [](float x) {
                           const float value = bf16_round(x);
                           if (!std::isfinite(value))
                               throw std::invalid_argument(
                                   "Mochi initial latents must be finite in BF16");
                           return value;
                       });
    }

    const auto token_start = std::chrono::steady_clock::now();
    auto positive_prompt = tokenize(request.prompt);
    auto negative_prompt =
        settings.guidance > 1.0F ? tokenize(settings.negative_prompt) : TokenizedPrompt{};
    const auto token_time = std::chrono::steady_clock::now() - token_start;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto start = std::chrono::steady_clock::now();
    Conditioning positive, negative;
    {
        auto encoder = loader_(kText);
        check_tensor(*encoder, "input_ids", {1, kTextLength}, DType::kInt32, true);
        check_tensor(*encoder, "text_mask", {1, kTextLength}, DType::kFloat32, true);
        check_tensor(*encoder, "text_embeddings", {1, kTextLength, kTextWidth}, DType::kFloat32,
                     false);
        positive = encode(*encoder, std::move(positive_prompt));
        if (!negative_prompt.ids.empty())
            negative = encode(*encoder, std::move(negative_prompt));
    }
    auto latents = denoise(std::move(sample), positive, negative, settings);
    internal::VideoResult result;
    result.frames = decode(latents);
    result.timestamps_seconds.resize(static_cast<std::size_t>(profile_.frames));
    for (std::size_t i = 0; i < result.timestamps_seconds.size(); ++i)
        result.timestamps_seconds[i] = static_cast<double>(i) / settings.fps;
    result.inference_ms = std::chrono::duration<double, std::milli>(
                              token_time + std::chrono::steady_clock::now() - start)
                              .count();
    return result;
}

} // namespace trtmc::mochi
