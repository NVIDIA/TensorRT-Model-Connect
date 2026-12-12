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
using internal::ConfigField;
using internal::ConfigKind;
const ConfigField fields[] = {
    {"num_steps", ConfigKind::I64, std::int64_t{4}, "Euler steps, from 1 to 8; -1 selects 4."},
    {"guidance_scale", ConfigKind::F64, 4.0, "Classifier-free guidance in [1,20]; -1 selects 4."},
    {"negative_prompt", ConfigKind::String, std::string_view{}, "Text for negative conditioning."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Nonnegative int32 noise seed; -1 samples a random seed."},
    {"height", ConfigKind::I64, std::int64_t{64},
     "Image height in pixels; 0 selects the fixed 64-pixel profile."},
    {"width", ConfigKind::I64, std::int64_t{64},
     "Image width in pixels; 0 selects the fixed 64-pixel profile."},
    {"num_samples", ConfigKind::I64, std::int64_t{1}, "One image per request."},
};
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
void utf8(std::string_view text) {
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
Pipeline::Tokens Pipeline::tokenize(std::string_view input) const {
    utf8(input);
    const std::string text(input);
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
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, fields)};
}

ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView options) {
    using internal::config_get;
    internal::validate_config(fields, options);
    const auto step_count = *config_get<std::int64_t>(options, fields, "num_steps");
    const auto steps = step_count == -1 ? 4 : step_count;
    const auto scale = *config_get<double>(options, fields, "guidance_scale");
    const auto height = *config_get<std::int64_t>(options, fields, "height");
    const auto width = *config_get<std::int64_t>(options, fields, "width");
    const auto seed = *config_get<std::int64_t>(options, fields, "seed");
    if (steps < 1 || steps > 8 || (scale != -1 && !(scale >= 1 && scale <= 20)) || seed < -1 ||
        seed > INT32_MAX || (height != 0 && height != 64) || (width != 0 && width != 64) ||
        *config_get<std::int64_t>(options, fields, "num_samples") != 1)
        throw internal::ConfigError("anima requires one 64x64 image, 1-8 steps, guidance in "
                                    "[1,20], and an int32 seed >= -1");
    float guidance = scale == -1 ? 4.F : static_cast<float>(scale);
    const auto initial = request.initial_latents;
    if (!initial.empty() &&
        (initial.size() != 1024 || !initial.data() ||
         reinterpret_cast<std::uintptr_t>(initial.data()) % alignof(float) != 0 ||
         !std::all_of(initial.begin(), initial.end(), [](float x) { return std::isfinite(x); })))
        throw std::invalid_argument("anima requires 1024 finite initial latent values");
    const auto negative_text = *config_get<std::string_view>(options, fields, "negative_prompt");
    const auto positive = tokenize(request.prompt), negative = tokenize(negative_text);
    std::vector<float> latents;
    if (!initial.empty())
        latents.assign(initial.begin(), initial.end());
    if (latents.empty()) {
        latents.resize(1024);
        std::mt19937 rng(seed >= 0 ? static_cast<std::uint32_t>(seed) : std::random_device{}());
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
    for (const auto& coefficient : schedules_.at(static_cast<int>(steps))) {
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
