/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/anima/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <unicode/utf8.h>
namespace trtmc::anima {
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
    const auto i = map.find(name);
    if (i == map.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("anima invalid engine output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("anima nonfinite engine output");
    return result;
}
void utf8(const std::string& text) {
    if (text.size() > 16384)
        throw internal::ConfigError("anima prompt exceeds its text profile");
    int32_t cursor = 0;
    while (cursor < static_cast<int32_t>(text.size())) {
        UChar32 cp;
        U8_NEXT(text.data(), cursor, static_cast<int32_t>(text.size()), cp);
        if (cp < 0)
            throw internal::ConfigError("anima requires valid UTF-8 text");
    }
}
} // namespace
Pipeline::Pipeline(Modules modules, BpeTokenizer qwen, T5Tokenizer t5, Schedules schedules)
    : modules_(std::move(modules)), qwen_(std::move(qwen)), t5_(std::move(t5)),
      schedules_(std::move(schedules)) {
    for (const auto& module : modules_)
        if (!module || !module->ok())
            throw std::invalid_argument("anima requires five valid TensorRT engines");
    for (int steps = 1; steps <= 8; ++steps) {
        const auto it = schedules_.find(steps);
        if (it == schedules_.end() || it->second.size() != static_cast<std::size_t>(steps))
            throw std::invalid_argument("anima invalid scheduler profile");
        const auto& schedule = it->second;
        constexpr float kSchedulerTolerance = 2e-7F;
        if (std::abs(schedule.front()[0] - 1.F) > kSchedulerTolerance)
            throw std::invalid_argument("anima Euler profile must start at timestep 1");
        for (std::size_t i = 0; i < schedule.size(); ++i) {
            const auto [timestep, delta] = schedule[i];
            const float next = i + 1 < schedule.size() ? schedule[i + 1][0] : 0.F;
            if (!std::isfinite(timestep) || !std::isfinite(delta) || timestep <= next ||
                !std::isfinite(next) || timestep > 1 || delta >= 0 || delta < -1 ||
                std::abs(delta - (next - timestep)) > kSchedulerTolerance)
                throw std::invalid_argument("anima invalid scheduler coefficients");
        }
    }
}
Pipeline::Tokens Pipeline::tokenize(const std::string& text) const {
    utf8(text);
    Tokens result{qwen_.encode(text), t5_.encode(text)};
    if (result.qwen.size() > 64 || result.t5.empty() || result.t5.size() > 64)
        throw internal::ConfigError("anima prompt exceeds its 64-token profile");
    return result;
}
std::vector<float> Pipeline::condition(const Tokens& tokens) {
    std::vector<std::int32_t> qids(64), tids(64);
    std::copy(tokens.qwen.begin(), tokens.qwen.end(), qids.begin());
    std::copy(tokens.t5.begin(), tokens.t5.end(), tids.begin());
    std::vector<float> qm(64), tm(64);
    std::fill(qm.begin(), qm.begin() + tokens.qwen.size(), 1);
    std::fill(tm.begin(), tm.begin() + tokens.t5.size(), 1);
    auto hidden =
        output(modules_[0]->forward({{"input_ids", tensor(qids.data(), {1, 64}, DType::kInt32)},
                                     {"attention_mask", tensor(qm.data(), {1, 64})}}),
               "text_hidden", {1, 64, 1024});
    return output(modules_[1]->forward({{"source_hidden", tensor(hidden.data(), {1, 64, 1024})},
                                        {"target_ids", tensor(tids.data(), {1, 64}, DType::kInt32)},
                                        {"source_mask", tensor(qm.data(), {1, 64})},
                                        {"target_mask", tensor(tm.data(), {1, 64})}}),
                  "conditioning", {1, 512, 1024});
}
ImageResult Pipeline::generate_image(const std::string& prompt,
                                     const ImageGenerationConfig& config) {
    const int steps = config.num_steps == -1 ? 4 : config.num_steps;
    float guidance = config.guidance_scale == -1 ? 4 : config.guidance_scale;
    if (config.num_samples != 1 || config.seed < -1 || steps < 1 || steps > 8 ||
        !std::isfinite(guidance) || guidance < 1 || guidance > 20 || config.cfg_scale != -1 ||
        config.sde_gamma != -1 || (config.height != 0 && config.height != 64) ||
        (config.width != 0 && config.width != 64))
        throw internal::ConfigError(
            "anima supports one 64x64 image, 1-8 Euler steps and guidance in [1,20]");
    if (!config.initial_latents.empty() &&
        (config.initial_latents.size() != 1024 ||
         !std::all_of(config.initial_latents.begin(), config.initial_latents.end(),
                      [](float v) { return std::isfinite(v); })))
        throw internal::ConfigError("anima requires 1024 finite initial latent values");
    const auto positive = tokenize(prompt), negative = tokenize(config.negative_prompt);
    auto latents = config.initial_latents;
    if (latents.empty()) {
        latents.resize(1024);
        std::mt19937 rng(config.seed >= 0 ? static_cast<std::uint32_t>(config.seed)
                                          : std::random_device{}());
        std::uniform_real_distribution<double> uniform(0, 1);
        for (std::size_t i = 0; i < latents.size(); i += 2) {
            double u = 0;
            while (u <= 0)
                u = uniform(rng);
            const double radius = std::sqrt(-2 * std::log(u)),
                         angle = 6.2831853071795864769 * uniform(rng);
            latents[i] = static_cast<float>(radius * std::cos(angle));
            latents[i + 1] = static_cast<float>(radius * std::sin(angle));
        }
    }
    auto cond = condition(positive), uncond = condition(negative);
    const std::vector<std::int64_t> shape{1, 16, 1, 8, 8};
    for (const auto& coefficient : schedules_.at(steps)) {
        float timestep = coefficient[0], dt = coefficient[1];
        auto noise = [&](std::vector<float>& context) {
            return output(
                modules_[2]->forward({{"latents", tensor(latents.data(), shape)},
                                      {"timestep", tensor(&timestep, {1})},
                                      {"conditioning", tensor(context.data(), {1, 512, 1024})}}),
                "noise", shape);
        };
        auto cp = noise(cond), up = noise(uncond);
        latents = output(modules_[3]->forward({{"latents", tensor(latents.data(), shape)},
                                               {"conditional", tensor(cp.data(), shape)},
                                               {"unconditional", tensor(up.data(), shape)},
                                               {"dt", tensor(&dt, {1, 1, 1, 1, 1})},
                                               {"guidance", tensor(&guidance, {1, 1, 1, 1, 1})}}),
                         "next_latents", shape);
    }
    auto decoded = output(modules_[4]->forward({{"latent_input", tensor(latents.data(), shape)}}),
                          "decoded", {1, 3, 1, 64, 64});
    ImageResult result;
    result.height = 64;
    result.width = 64;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels.resize(64 * 64 * 3);
    for (int i = 0; i < 64 * 64; ++i)
        for (int c = 0; c < 3; ++c)
            result.pixels[i * 3 + c] = std::clamp(decoded[c * 64 * 64 + i] * 0.5F + 0.5F, 0.F, 1.F);
    return result;
}
} // namespace trtmc::anima
