/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/pipeline.h"

#include "families/lumina/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace trtmc::lumina {
namespace {

constexpr int64_t kImageSize = 1024;
constexpr int64_t kLatentSize = kImageSize / 8;
constexpr std::size_t kLatentCount = 4 * kLatentSize * kLatentSize;
constexpr int64_t kTextLength = 256;
constexpr int64_t kTextWidth = 2048;
constexpr std::size_t kMaxPromptBytes = 65536;
constexpr auto kFloat = DType::kFloat32;
constexpr auto kInt = DType::kInt32;

constexpr std::array kFields{
    internal::ConfigField{"negative_prompt", internal::ConfigKind::String, std::string_view{},
                          "Negative prompt for classifier-free guidance"},
    internal::ConfigField{"num_steps", internal::ConfigKind::I64, int64_t{30},
                          "FlowMatch Euler steps"},
    internal::ConfigField{"guidance_scale", internal::ConfigKind::F64, 4.0,
                          "Classifier-free guidance scale"},
    internal::ConfigField{"seed", internal::ConfigKind::I64, int64_t{0}, "Noise seed"},
    internal::ConfigField{"height", internal::ConfigKind::I64, kImageSize, "Image height"},
    internal::ConfigField{"width", internal::ConfigKind::I64, kImageSize, "Image width"},
};

void require_tensor(const ITrtModule& module, const char* name, std::vector<int64_t> shape,
                    DType type, bool input) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    if (!exists || module.tensor_shape(name) != shape || module.tensor_dtype(name) != type)
        throw std::invalid_argument(std::string("Lumina-Next engine tensor mismatch: ") + name);
}

std::vector<float> run_engine(ITrtModule& module, const TensorMap& inputs, const char* name,
                              std::size_t count) {
    const auto result = module.forward(inputs);
    const auto found = result.find(name);
    if (found == result.end() || found->second.dtype != kFloat || found->second.numel() != count ||
        found->second.data == nullptr)
        throw std::runtime_error(std::string("Lumina-Next engine did not return ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> output(data, data + count);
    if (std::any_of(output.begin(), output.end(), [](float v) { return !std::isfinite(v); }))
        throw std::runtime_error(std::string("Lumina-Next engine returned nonfinite ") + name);
    return output;
}

// Box-Muller pairs from MT19937 integers, with open-interval uniforms. The
// mapping is reproducible independently of a standard library's normal_distribution.
std::vector<float> noise(std::mt19937& rng) {
    std::vector<float> result(kLatentCount);
    constexpr double scale = 1.0 / 4294967296.0;
    constexpr double kTwoPi = 6.28318530717958647693;
    for (std::size_t i = 0; i < result.size(); i += 2) {
        const double u = (rng() + 0.5) * scale;
        const double v = (rng() + 0.5) * scale;
        const double radius = std::sqrt(-2.0 * std::log(u));
        const double angle = kTwoPi * v;
        result[i] = static_cast<float>(radius * std::cos(angle));
        result[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
    return result;
}

} // namespace

Pipeline::Pipeline(const ModuleLoader& load, LuminaBpeTokenizer tokenizer)
    : tokenizer_(std::move(tokenizer)), encoder_(load("text_encoder.plan")),
      transformer_(load("transformer.plan")), vae_(load("vae.plan")) {
    const auto& asset = tokenizer_.asset();
    if (asset.pieces.size() != 256000 || asset.bos_id != 2 || asset.eos_id != 1 ||
        asset.pad_id != 0)
        throw std::invalid_argument("Lumina-Next tokenizer vocabulary mismatch");
    require_tensor(*encoder_, "input_ids", {1, kTextLength}, kInt, true);
    require_tensor(*encoder_, "text_embeddings", {1, kTextLength, kTextWidth}, kFloat, false);
    require_tensor(*transformer_, "latents", {1, 4, kLatentSize, kLatentSize}, kFloat, true);
    require_tensor(*transformer_, "text_embeddings", {1, kTextLength, kTextWidth}, kFloat, true);
    require_tensor(*transformer_, "text_mask", {1, kTextLength, 1}, kFloat, true);
    require_tensor(*transformer_, "timestep", {1, 1, 1}, kFloat, true);
    require_tensor(*transformer_, "velocity", {1, 4, kLatentSize, kLatentSize}, kFloat, false);
    require_tensor(*vae_, "latents", {1, 4, kLatentSize, kLatentSize}, kFloat, true);
    require_tensor(*vae_, "image", {1, 3, kImageSize, kImageSize}, kFloat, false);
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {kFields.data(), kFields.size()})};
}

Pipeline::Encoded Pipeline::encode(std::string_view text, bool positive, std::size_t limit) {
    const std::string normalized = positive ? normalize_caption(text) : std::string(text);
    auto ids = tokenizer_.encode_prompt(normalized, limit);
    const auto count = ids.size();
    ids.resize(kTextLength, tokenizer_.asset().pad_id);
    Encoded result{
        run_engine(*encoder_, {{"input_ids", {ids.data(), {1, kTextLength}, kInt}}},
                   "text_embeddings", kTextLength * kTextWidth),
        std::vector<float>(kTextLength),
        count,
    };
    std::fill_n(result.mask.begin(), count, 1.0F);
    return result;
}

std::vector<float> Pipeline::denoise(std::vector<float>& latents, Encoded& text, float timestep) {
    return run_engine(
        *transformer_,
        {{"latents", {latents.data(), {1, 4, kLatentSize, kLatentSize}, kFloat}},
         {"text_embeddings", {text.embeddings.data(), {1, kTextLength, kTextWidth}, kFloat}},
         {"text_mask", {text.mask.data(), {1, kTextLength, 1}, kFloat}},
         {"timestep", {&timestep, {1, 1, 1}, kFloat}}},
        "velocity", kLatentCount);
}

internal::ImageResult Pipeline::decode(std::vector<float>& latents) {
    for (float& value : latents)
        value = round_bf16(value / 0.13025F);
    constexpr auto pixels = static_cast<std::size_t>(kImageSize * kImageSize);
    const auto image =
        run_engine(*vae_, {{"latents", {latents.data(), {1, 4, kLatentSize, kLatentSize}, kFloat}}},
                   "image", 3 * pixels);
    internal::ImageResult result;
    result.height = kImageSize;
    result.width = kImageSize;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels.resize(3 * pixels);
    for (std::size_t p = 0; p < pixels; ++p)
        for (std::size_t c = 0; c < 3; ++c) {
            const float value = std::clamp(image[c * pixels + p] * 0.5F + 0.5F, 0.0F, 1.0F);
            result.pixels[p * 3 + c] = value;
        }
    return result;
}

internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    const Span<const internal::ConfigField> fields{kFields.data(), kFields.size()};
    internal::validate_config(fields, config);
    const auto steps = *internal::config_get<int64_t>(config, fields, "num_steps");
    const auto scale = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto seed = *internal::config_get<int64_t>(config, fields, "seed");
    if (steps < 1 || steps > 1000 || !std::isfinite(scale) || scale < 0.0 || scale > 100.0 ||
        seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid Lumina-Next step count, guidance scale or noise seed");
    if (*internal::config_get<int64_t>(config, fields, "height") != kImageSize ||
        *internal::config_get<int64_t>(config, fields, "width") != kImageSize)
        throw std::invalid_argument("Lumina-Next is built for 1024x1024 images");
    const auto negative_text =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");

    if (request.prompt.size() > kMaxPromptBytes ||
        (scale > 1.0 && negative_text.size() > kMaxPromptBytes))
        throw std::invalid_argument("Lumina-Next prompts must be at most 64 KiB");

    std::mt19937 initial_rng(static_cast<std::uint32_t>(seed));
    std::vector<float> latents;
    if (request.initial_latents.empty()) {
        latents = noise(initial_rng);
    } else {
        if (request.initial_latents.size() != kLatentCount ||
            std::any_of(request.initial_latents.begin(), request.initial_latents.end(),
                        [](float value) { return !std::isfinite(value); }))
            throw std::invalid_argument(
                "Lumina-Next replay requires 4x128x128 finite float32 latents");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
    }

    for (auto& latent : latents) {
        latent = round_bf16(latent);
        if (!std::isfinite(latent))
            throw std::invalid_argument("Lumina-Next replay latents must fit BF16");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto positive = encode(request.prompt, true, kTextLength);
    Encoded negative;
    if (scale > 1.0) {
        const auto padded_positive_count = (positive.count + 7) / 8 * 8;
        negative = encode(negative_text, false, padded_positive_count);
    }

    const auto sigmas = sigma_schedule(steps);
    for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
        const float timestep = 1.0F - (sigmas[step] * 1000.0F) / 1000.0F;
        auto velocity = denoise(latents, positive, timestep);
        if (scale > 1.0) {
            const auto baseline = denoise(latents, negative, timestep);
            for (std::size_t i = 0; i < 3 * kLatentSize * kLatentSize; ++i)
                velocity[i] = guided_velocity(velocity[i], baseline[i], static_cast<float>(scale));
        }
        for (std::size_t i = 0; i < latents.size(); ++i)
            latents[i] = next_latent(latents[i], velocity[i], sigmas[step], sigmas[step + 1]);
    }
    return decode(latents);
}

} // namespace trtmc::lumina
