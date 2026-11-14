/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan_video/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
namespace trtmc::hunyuan_video {
namespace {
Tensor tensor(void* ptr, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor result;
    result.data = ptr;
    result.shape = std::move(shape);
    result.dtype = dtype;
    return result;
}
std::vector<float> output(const TensorMap& map, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto it = map.find(name);
    if (it == map.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.shape != shape)
        throw std::runtime_error("hunyuan_video invalid engine output " + name);
    const auto* p = static_cast<const float*>(it->second.data);
    std::vector<float> result(p, p + it->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("hunyuan_video nonfinite engine output");
    return result;
}
} // namespace
Pipeline::Pipeline(Modules modules, BpeTokenizer llama, ClipTokenizer clip, Schedules schedules,
                   std::vector<float> time, std::vector<float> rope)
    : modules_(std::move(modules)), llama_(std::move(llama)), clip_(std::move(clip)),
      schedules_(std::move(schedules)), time_exponents_(std::move(time)),
      rope_exponents_(std::move(rope)) {
    for (const auto& module : modules_)
        if (!module || !module->ok())
            throw std::invalid_argument("hunyuan_video requires five valid TensorRT engines");
    if (time_exponents_.size() != 128 || rope_exponents_.size() != 64 ||
        time_exponents_.front() != 0 ||
        !std::all_of(time_exponents_.begin(), time_exponents_.end(),
                     [](float x) { return std::isfinite(x) && x <= 0 && x > -10; }) ||
        !std::all_of(rope_exponents_.begin(), rope_exponents_.end(),
                     [](float x) { return std::isfinite(x) && x >= 0 && x < 1; }))
        throw std::invalid_argument("hunyuan_video invalid positional exponent tables");
    for (int steps = 1; steps <= 8; ++steps) {
        const auto i = schedules_.find(steps);
        if (i == schedules_.end() || i->second.size() != static_cast<std::size_t>(steps))
            throw std::invalid_argument("hunyuan_video invalid step profile");
        float sum = 0;
        for (const auto& item : i->second) {
            if (!std::isfinite(item[0]) || item[0] <= 0 || item[0] > 1000 ||
                !std::isfinite(item[1]) || item[1] >= 0 || item[1] < -1)
                throw std::invalid_argument("hunyuan_video invalid flow coefficients");
            sum += item[1];
        }
        if (std::abs(sum + 1) > 1e-5F)
            throw std::invalid_argument("hunyuan_video incomplete flow schedule");
    }
}
Pipeline::Tokens Pipeline::tokenize(const std::string& prompt) const {
    Tokens result{llama_.encode(llama_prompt(prompt)), clip_.encode(prompt)};
    if (result.llama.size() <= 95 || result.llama.size() > 111 || result.clip.size() > 77)
        throw std::invalid_argument(
            "hunyuan_video prompt exceeds its 16-position conditioning profile");
    return result;
}
Pipeline::Conditioning Pipeline::condition(const Tokens& tokens) {
    std::vector<std::int32_t> ids(111, 128258), positions(111);
    std::copy(tokens.llama.begin(), tokens.llama.end(), ids.begin());
    std::vector<float> bias(111 * 111, -1e30F), mask(16);
    for (int q = 0; q < 111; ++q) {
        positions[q] = q;
        for (int k = 0; k <= q && k < static_cast<int>(tokens.llama.size()); ++k)
            bias[q * 111 + k] = 0;
    }
    for (int i = 0; i < 16; ++i)
        mask[i] = 95 + i < static_cast<int>(tokens.llama.size()) ? 1.F : 0.F;
    auto hidden = output(
        modules_[0]->forward({{"input_ids", tensor(ids.data(), {1, 111}, DType::kInt32)},
                              {"position_ids", tensor(positions.data(), {1, 111}, DType::kInt32)},
                              {"attention_bias", tensor(bias.data(), {1, 1, 111, 111})}}),
        "text_hidden", {1, 16, 4096});
    ids.assign(77, 49407);
    std::copy(tokens.clip.begin(), tokens.clip.end(), ids.begin());
    std::int32_t pool =
        static_cast<std::int32_t>(std::max_element(ids.begin(), ids.end()) - ids.begin());
    auto pooled =
        output(modules_[1]->forward({{"input_ids", tensor(ids.data(), {1, 77}, DType::kInt32)},
                                     {"pool_index", tensor(&pool, {1}, DType::kInt32)}}),
               "pooled_projection", {1, 768});
    return {std::move(hidden), std::move(mask), std::move(pooled)};
}
ImageResult Pipeline::generate_image(const std::string& prompt,
                                     const ImageGenerationConfig& config) {
    const int steps = config.num_steps == -1 ? 2 : config.num_steps;
    float guidance = config.guidance_scale == -1 ? 6.F : config.guidance_scale;
    if (steps < 1 || steps > 8 || config.seed < -1 || config.num_samples != 1 ||
        !std::isfinite(guidance) || guidance < 1 || guidance > 20 ||
        (config.cfg_scale != -1 && config.cfg_scale != 1) || config.sde_gamma != -1 ||
        !config.negative_prompt.empty() || (config.height != 0 && config.height != 64) ||
        (config.width != 0 && config.width != 64))
        throw std::invalid_argument("hunyuan_video supports one five-frame 64x64 video, 1-8 steps "
                                    "and embedded guidance in [1,20]");
    if (!config.initial_latents.empty() &&
        (config.initial_latents.size() != 2048 ||
         !std::all_of(config.initial_latents.begin(), config.initial_latents.end(),
                      [](float x) { return std::isfinite(x); })))
        throw std::invalid_argument("hunyuan_video requires 2048 finite initial latent values");
    const auto tokens = tokenize(prompt);
    auto latent = config.initial_latents;
    if (latent.empty()) {
        latent.resize(2048);
        std::mt19937 rng(config.seed >= 0 ? static_cast<std::uint32_t>(config.seed)
                                          : std::random_device{}());
        std::uniform_real_distribution<double> uniform(0, 1);
        for (std::size_t i = 0; i < latent.size(); i += 2) {
            double u = 0;
            while (u <= 0)
                u = uniform(rng);
            const double radius = std::sqrt(-2 * std::log(u)),
                         angle = 6.2831853071795864769 * uniform(rng);
            latent[i] = static_cast<float>(radius * std::cos(angle));
            latent[i + 1] = static_cast<float>(radius * std::sin(angle));
        }
    }
    auto context = condition(tokens);
    guidance *= 1000;
    const std::vector<std::int64_t> shape{1, 16, 2, 8, 8};
    for (const auto& entry : schedules_.at(steps)) {
        float timestep = entry[0], dt = entry[1];
        auto noise =
            output(modules_[2]->forward(
                       {{"sample", tensor(latent.data(), shape)},
                        {"text_hidden", tensor(context.text.data(), {1, 16, 4096})},
                        {"text_mask", tensor(context.mask.data(), {1, 16})},
                        {"pooled_projection", tensor(context.pooled.data(), {1, 768})},
                        {"timestep", tensor(&timestep, {1})},
                        {"guidance", tensor(&guidance, {1})},
                        {"time_exponents", tensor(time_exponents_.data(), {1, 128})},
                        {"rope_exponents", tensor(rope_exponents_.data(), {1, 1, 1, 64})}}),
                   "noise", shape);
        latent = output(modules_[3]->forward({{"latents", tensor(latent.data(), shape)},
                                              {"prediction", tensor(noise.data(), shape)},
                                              {"dt", tensor(&dt, {1, 1, 1, 1, 1})}}),
                        "next_latents", shape);
    }
    auto decoded = output(modules_[4]->forward({{"latents", tensor(latent.data(), shape)}}),
                          "decoded", {1, 3, 5, 64, 64});
    ImageResult result;
    result.height = 64;
    result.width = 64;
    result.channels = 3;
    result.num_frames = 5;
    result.pixels.resize(5 * 64 * 64 * 3);
    for (int frame = 0; frame < 5; ++frame)
        for (int pixel = 0; pixel < 64 * 64; ++pixel)
            for (int channel = 0; channel < 3; ++channel)
                result.pixels[(frame * 64 * 64 + pixel) * 3 + channel] = std::clamp(
                    decoded[(channel * 5 + frame) * 64 * 64 + pixel] * .5F + .5F, 0.F, 1.F);
    return result;
}
} // namespace trtmc::hunyuan_video
