/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flux/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc {
namespace {
// Both checkpoint tokenizers may truncate or discard whitespace. Bound the borrowed
// transport separately from the family's model-specific token handling.
constexpr std::size_t kMaxSourceBytes = 1024 * 1024;
// Every denoising step allocates one FP64 sigma and one FP32 timestep in the
// native scheduler. Limit the new caller-controlled workload before any engine call.
constexpr std::int32_t kMaxTaskSteps = 10000;
} // namespace
std::vector<internal::TaskInstance> FluxPipeline::task_bindings() {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    std::vector<internal::TaskInstance> tasks{
        internal::bind<internal::ITextToImage>(*this, fields)};
    if (native_batch_size_ > 1)
        tasks.push_back(internal::bind<internal::IBatchTextToImage>(*this, fields));
    return tasks;
}
FluxPipeline::Settings FluxPipeline::settings(internal::ConfigView values, bool batch) const {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, values);
    auto integer = [&](auto name) {
        return *internal::config_get<std::int64_t>(values, fields, name);
    };
    auto number = [&](auto name) {
        const auto d = *internal::config_get<double>(values, fields, name);
        if (!std::isfinite(d) || std::abs(d) > std::numeric_limits<float>::max() ||
            (d > 0 && static_cast<float>(d) == 0))
            throw internal::ConfigError(std::string("FLUX value outside float32 range: ") + name);
        return d < 0 ? -1.F : static_cast<float>(d);
    };
    const auto matches_dimension = [&](const char* name, std::int32_t built) {
        const auto requested = integer(name);
        return requested == built || (requested == 0 && primary_ == IImageGeneration::kTask);
    };
    if (!matches_dimension("height", config_.video_height) ||
        !matches_dimension("width", config_.video_width))
        throw internal::ConfigError(
            "FLUX requires the output height and width stored in the bundle");
    const auto requested_steps = integer("num_steps");
    if (requested_steps < INT32_MIN || requested_steps >= INT32_MAX)
        throw internal::ConfigError("FLUX step count exceeds the native scheduler range");
    const auto seed = integer("seed");
    if (seed < INT32_MIN || seed > (batch ? std::int64_t{UINT32_MAX} : std::int64_t{INT32_MAX}))
        throw internal::ConfigError("FLUX seed exceeds its native integer range");
    const auto negative =
        *internal::config_get<std::string_view>(values, fields, "negative_prompt");
    if (negative.size() > kMaxSourceBytes || (!negative.empty() && !negative.data()))
        throw internal::ConfigError("FLUX negative text exceeds the 1 MiB Task limit");
    Settings result{};
    result.seed = seed < 0 ? 42U : static_cast<std::uint32_t>(seed);
    result.config.num_steps =
        requested_steps > 0 ? static_cast<int32_t>(requested_steps) : config_.num_inference_steps;
    if (result.config.num_steps > kMaxTaskSteps)
        throw internal::ConfigError("FLUX public Tasks support at most 10000 denoising steps");
    const float guidance = number("guidance_scale");
    result.config.guidance_scale = guidance < 0 ? config_.guidance_scale : guidance;
    (void)number("cfg_scale");
    if (config_.true_cfg)
        result.config.negative_prompt = negative;
    return result;
}
void FluxPipeline::validate_input(const internal::TextToImageRequest& input) const {
    if (input.prompt.size() > kMaxSourceBytes || (!input.prompt.empty() && !input.prompt.data()))
        throw std::invalid_argument("FLUX text exceeds the 1 MiB Task limit");
    if (!input.initial_latents.empty()) {
        const auto expected = static_cast<std::size_t>(config_.z_dim) * h_latent_ * w_latent_;
        if (input.initial_latents.size() != expected || !input.initial_latents.data() ||
            reinterpret_cast<std::uintptr_t>(input.initial_latents.data()) % alignof(float) ||
            !std::all_of(input.initial_latents.begin(), input.initial_latents.end(),
                         [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument(
                "FLUX requires the complete finite float32 initial latent tensor");
    }
}
ImageResult FluxPipeline::run(const internal::TextToImageRequest& input,
                              internal::ConfigView values) {
    validate_input(input);
    auto options = settings(values, false);
    if (!input.initial_latents.empty())
        options.config.initial_latents.assign(input.initial_latents.begin(),
                                              input.initial_latents.end());
    auto images = generate_batch({input.prompt}, {options.seed}, options.config, false);
    return std::move(images.at(0));
}
std::vector<ImageResult> FluxPipeline::run_batch(const internal::BatchTextToImageRequest& input) {
    if (native_batch_size_ <= 1)
        throw std::invalid_argument("FLUX bundle does not contain a batched denoiser");
    if (input.items.empty() || input.items.size() > INT32_MAX || !input.items.data())
        throw std::invalid_argument("FLUX requires a nonempty representable batch");
    std::vector<std::string_view> prompts;
    std::vector<std::uint32_t> seeds;
    ImageGenerationConfig common;
    for (const auto& item : input.items) {
        validate_input(item.input);
        auto next = settings(item.config, true);
        if (!item.input.initial_latents.empty() && input.items.size() != 1)
            throw std::invalid_argument("FLUX batched replay accepts a single item");
        if (prompts.empty()) {
            common = std::move(next.config);
            if (!item.input.initial_latents.empty())
                common.initial_latents.assign(item.input.initial_latents.begin(),
                                              item.input.initial_latents.end());
        } else if (next.config.num_steps != common.num_steps ||
                   next.config.guidance_scale != common.guidance_scale ||
                   next.config.negative_prompt != common.negative_prompt) {
            throw internal::ConfigError(
                "FLUX batch items share the denoising schedule and conditioning settings");
        }
        prompts.emplace_back(item.input.prompt);
        seeds.push_back(next.seed);
    }
    return generate_batch(prompts, seeds, common, false);
}
} // namespace trtmc
