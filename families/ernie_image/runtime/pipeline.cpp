/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie_image/runtime/pipeline.h"

#include "families/ernie_image/runtime/noise.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace trtmc::ernie_image {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType type = DType::kFloat32) {
    Tensor t;
    t.data = data;
    t.shape = std::move(shape);
    t.dtype = type;
    return t;
}
std::vector<float> output(const TensorMap& outputs, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error("ernie_image invalid engine output: " + name);
    std::size_t count = 1;
    for (const auto d : shape)
        count *= static_cast<std::size_t>(d);
    const auto* values = static_cast<const float*>(found->second.data);
    if (!std::all_of(values, values + count, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("ernie_image nonfinite engine output: " + name);
    return {values, values + count};
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> dit,
                   std::unique_ptr<ITrtModule> decoder, Tokenizer tokenizer)
    : text_(std::move(text)), dit_(std::move(dit)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)) {
    if (!text_ || !dit_ || !decoder_ || !text_->ok() || !dit_->ok() || !decoder_->ok())
        throw std::invalid_argument("ernie_image requires three loaded engines");
}

ImageResult Pipeline::generate_image(const std::string& prompt,
                                     const ImageGenerationConfig& config) {
    const int steps = config.num_steps == -1 ? 50 : config.num_steps;
    const float guidance = config.guidance_scale == -1 ? 4.0F : config.guidance_scale;
    if (config.num_samples != 1 || (config.height != 0 && config.height != 64) ||
        (config.width != 0 && config.width != 64) || steps <= 0 || steps > 1000 ||
        !std::isfinite(guidance) || guidance < 0 || config.cfg_scale != -1 ||
        config.sde_gamma != -1)
        throw internal::ConfigError(
            "ernie_image requires one 64x64 image, 1..1000 steps and finite guidance");
    constexpr std::size_t kMaximumPromptBytes = 8 * 1024;
    if (prompt.size() > kMaximumPromptBytes ||
        (guidance > 1 && config.negative_prompt.size() > kMaximumPromptBytes))
        throw internal::ConfigError("ernie_image prompt exceeds 8 KiB");
    auto ids = tokenizer_.encode(prompt);
    std::vector<std::int32_t> negative;
    if (guidance > 1)
        negative = tokenizer_.encode(config.negative_prompt);
    if (ids.size() > 128 || negative.size() > 128)
        throw internal::ConfigError("ernie_image prompt exceeds 128 tokens");
    auto sample = config.initial_latents;
    if (!sample.empty() &&
        (sample.size() != 256 ||
         !std::all_of(sample.begin(), sample.end(), [](float x) { return std::isfinite(x); })))
        throw internal::ConfigError(
            "ernie_image initial_latents must contain 256 finite packed CHW values");
    if (sample.empty()) {
        const auto seed =
            config.seed >= 0 ? static_cast<std::uint32_t>(config.seed) : std::random_device{}();
        sample = Noise(seed).normal(256);
    }
    struct Conditioning {
        std::vector<float> features, mask;
    };
    auto encode = [&](std::vector<std::int32_t> tokens) {
        Conditioning c;
        c.mask.resize(128);
        std::fill_n(c.mask.begin(), tokens.size(), 1.0F);
        tokens.resize(128, 0);
        c.features =
            output(text_->forward({{"input_ids", tensor(tokens.data(), {1, 128}, DType::kInt32)}}),
                   "features", {1, 128, 32});
        return c;
    };
    auto positive = encode(ids);
    Conditioning unconditional;
    if (guidance > 1)
        unconditional = encode(negative);
    auto predict = [&](Conditioning& c, float time) {
        return output(dit_->forward({{"latents", tensor(sample.data(), {1, 16, 4, 4})},
                                     {"timestep", tensor(&time, {1})},
                                     {"text", tensor(c.features.data(), {1, 128, 32})},
                                     {"text_mask", tensor(c.mask.data(), {1, 128})}}),
                      "noise", {1, 16, 4, 4});
    };
    for (int i = 0; i < steps; ++i) {
        const float sigma = 1.0F - static_cast<float>(i) / steps;
        const float next = 1.0F - static_cast<float>(i + 1) / steps;
        auto noise = predict(positive, sigma * 1000.0F);
        if (guidance > 1) {
            const auto uncond = predict(unconditional, sigma * 1000.0F);
            for (std::size_t j = 0; j < noise.size(); ++j)
                noise[j] = uncond[j] + guidance * (noise[j] - uncond[j]);
        }
        for (std::size_t j = 0; j < sample.size(); ++j)
            sample[j] += (next - sigma) * noise[j];
    }
    ImageResult result;
    result.height = result.width = 64;
    result.channels = 3;
    result.pixels = output(decoder_->forward({{"latents", tensor(sample.data(), {1, 16, 4, 4})}}),
                           "pixels", {1, 64, 64, 3});
    return result;
}
} // namespace trtmc::ernie_image
