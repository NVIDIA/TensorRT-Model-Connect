/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ddpm/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::ddpm {
namespace {
const internal::ConfigField generation_fields[] = {
    {"num_steps", internal::ConfigKind::I64, std::nullopt, "Number of denoising steps"},
    {"seed", internal::ConfigKind::I64, internal::ConfigValue{int64_t{0}}, "Random seed"},
};
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> unet, std::int32_t size, std::vector<float> alphas)
    : unet_(std::move(unet)), size_(size), scheduler_(std::move(alphas)) {
    if (!unet_ || !unet_->ok() || size_ <= 0)
        throw std::invalid_argument("ddpm requires a loaded UNet and positive image size");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, generation_fields)};
}

ImageResult Pipeline::run(const internal::TextToImageRequest& input, internal::ConfigView options) {
    internal::validate_config(generation_fields, options);
    const auto steps = internal::config_get<int64_t>(options, generation_fields, "num_steps")
                           .value_or(scheduler_.training_steps());
    const auto seed = internal::config_get<int64_t>(options, generation_fields, "seed").value();
    if (steps <= 0 || steps > scheduler_.training_steps() || seed < 0 ||
        seed > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("ddpm invalid denoising step count or seed");
    const auto expected = 3U * static_cast<std::size_t>(size_) * size_;
    if (!input.initial_latents.empty() && input.initial_latents.size() != expected)
        throw std::invalid_argument("ddpm initial_latents must match the checkpoint resolution");
    ImageGenerationConfig request;
    request.num_steps = static_cast<std::int32_t>(steps);
    request.seed = static_cast<std::int32_t>(seed);
    if (!input.initial_latents.empty())
        request.initial_latents.assign(input.initial_latents.begin(), input.initial_latents.end());
    return generate_image(std::string(input.prompt), request);
}

ImageResult Pipeline::generate_image(const std::string& prompt,
                                     const ImageGenerationConfig& config) {
    if (!prompt.empty() || !config.negative_prompt.empty() || config.guidance_scale > 1.0F)
        throw std::invalid_argument("ddpm is unconditional and does not accept prompt guidance");
    if (config.num_samples != 1 || (config.height != 0 && config.height != size_) ||
        (config.width != 0 && config.width != size_))
        throw std::invalid_argument("ddpm supports one image at the checkpoint resolution");
    const auto schedule = scheduler_.timesteps(config.num_steps == -1 ? scheduler_.training_steps()
                                                                      : config.num_steps);
    const auto plane = static_cast<std::size_t>(size_) * size_;
    const auto count = 3 * plane;
    GaussianStream random(config.seed >= 0 ? static_cast<std::uint32_t>(config.seed) : 0U);
    auto sample = config.initial_latents;
    if (sample.empty()) {
        sample.resize(count);
        for (auto& value : sample)
            value = random.next();
    }
    if (sample.size() != count || !std::all_of(sample.begin(), sample.end(),
                                               [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("ddpm initial_latents must be finite CHW pixel-space noise");
    for (std::size_t index = 0; index < schedule.size(); ++index) {
        auto timestep = schedule[index];
        Tensor image;
        image.data = sample.data();
        image.shape = {1, 3, size_, size_};
        image.dtype = DType::kFloat32;
        Tensor time;
        time.data = &timestep;
        time.shape = {1};
        time.dtype = DType::kInt32;
        const auto outputs = unet_->forward({{"sample", image}, {"timestep", time}});
        const auto found = outputs.find("noise");
        if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
            found->second.shape != image.shape || !found->second.data)
            throw std::runtime_error("ddpm denoiser returned an invalid noise tensor");
        const auto* noise = static_cast<const float*>(found->second.data);
        if (!std::all_of(noise, noise + count, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("ddpm denoiser returned nonfinite noise");
        const auto previous = index + 1 < schedule.size() ? schedule[index + 1] : -1;
        scheduler_.step(sample.data(), noise, count, timestep, previous, random);
    }
    ImageResult result;
    result.height = result.width = size_;
    result.channels = 3;
    result.pixels.resize(count);
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = sample[channel * plane + pixel];
            if (!std::isfinite(value))
                throw std::runtime_error("ddpm sampler returned nonfinite pixels");
            result.pixels[pixel * 3 + channel] = std::clamp(value * 0.5F + 0.5F, 0.0F, 1.0F);
        }
    }
    return result;
}

} // namespace trtmc::ddpm
