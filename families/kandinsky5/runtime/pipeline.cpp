/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky5/runtime/pipeline.h"

#include "families/kandinsky5/runtime/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
namespace trtmc::kandinsky5 {
namespace {
constexpr std::size_t kMaxPromptBytes = 64 * 1024;
constexpr std::size_t kLatentValues = 16 * 128 * 128;

const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{50}, "Flow Euler steps, 1 through 1000"},
     {"guidance_scale", internal::ConfigKind::F64, 3.5,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0},
      "Portable Gaussian initialization seed; replay supplies initial noise directly"}}};
std::vector<float> output(const TensorMap& values, const char* key, size_t count) {
    const auto found = values.find(key);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("kandinsky5 invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("kandinsky5 nonfinite component output");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> clip,
                   std::unique_ptr<ITrtModule> denoiser, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<ITokenizer> tokenizer,
                   std::unique_ptr<ITokenizer> clip_tokenizer, RuntimeConfig config)
    : text_(std::move(text)), clip_(std::move(clip)), denoiser_(std::move(denoiser)),
      decoder_(std::move(decoder)), tokenizer_(std::move(tokenizer)),
      clip_tokenizer_(std::move(clip_tokenizer)), config_(std::move(config)) {
    if (!clip_ || !clip_->ok() || !clip_tokenizer_ || !text_ || !denoiser_ || !decoder_ ||
        !text_->ok() || !denoiser_->ok() || !decoder_->ok() || !tokenizer_ ||
        config_.height != 1024 || config_.width != 1024 || config_.latent_channels != 16 ||
        config_.latent_side != 128 || config_.text_tokens != 512 || config_.text_width != 3584 ||
        config_.schedules.size() != 1001)
        throw std::invalid_argument(
            "kandinsky5 requires its published components and fixed image profile");
    for (size_t count = 1; count < config_.schedules.size(); ++count) {
        if (config_.schedules[count].size() != count)
            throw std::invalid_argument("kandinsky5 schedule length is invalid");
        for (const auto& step : config_.schedules[count])
            if (!std::isfinite(step.time) || step.time < 0 || step.time > 1000 ||
                !std::isfinite(step.delta) || step.delta >= 0)
                throw std::invalid_argument("kandinsky5 schedule coefficients are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 50, seed = 0;
    double guidance = 3.5;
    for (const auto& entry : config) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "guidance_scale")
            guidance = internal::config_value_as<double>(entry.value);
    }
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw internal::ConfigError("kandinsky5 steps, seed or guidance is invalid");
    if (request.prompt.size() > kMaxPromptBytes)
        throw std::invalid_argument("kandinsky5 prompt exceeds 64 KiB before cleanup");
    if (!request.initial_latents.empty()) {
        if (request.initial_latents.size() != kLatentValues)
            throw std::invalid_argument("kandinsky5 replay requires NCHW [1,16,128,128]");
        if (!std::all_of(request.initial_latents.begin(), request.initial_latents.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument("kandinsky5 replay values must be finite");
    }
    for (unsigned char c : request.prompt)
        if (c > 127)
            throw std::invalid_argument("kandinsky5 currently accepts ASCII prompts");
    const auto prompt = clean_prompt(request.prompt);
    if (std::any_of(prompt.begin(), prompt.end(), [](unsigned char c) { return c >= 128; }))
        throw std::invalid_argument("kandinsky5 requires ASCII after HTML entity decoding");
    if (prompt.find("<|") != std::string::npos)
        throw std::invalid_argument("kandinsky5 does not accept tokenizer control tokens");
    auto encode = [&](std::string_view prompt) {
        auto ids =
            tokenizer_->encode(config_.prompt_prefix + std::string(prompt) + config_.prompt_suffix);
        if (ids.size() < 42 || ids.size() > 553)
            throw std::invalid_argument(
                "kandinsky5 prompt exceeds its 512-token conditioning profile");
        return output(
            text_->forward({{"input_ids",
                             {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}}}),
            "conditioning", (ids.size() - 41) * 3584);
    };
    auto encode_clip = [&](std::string_view prompt) {
        auto ids = clip_tokenizer_->encode(std::string(prompt));
        if (ids.size() > 77) {
            ids.resize(77);
            ids.back() = config_.clip_eos_token_id;
        }
        ids.resize(77, config_.clip_pad_token_id);
        return output(clip_->forward({{"input_ids", {ids.data(), {1, 77}, DType::kInt32}}}),
                      "pooled", 768);
    };
    auto condition = encode(prompt), pooled = encode_clip(prompt);
    auto negative = guidance > 1 ? encode("") : std::vector<float>();
    auto negative_pooled = guidance > 1 ? encode_clip("") : std::vector<float>();
    auto latents =
        request.initial_latents.empty()
            ? initial_noise(static_cast<uint64_t>(seed), kLatentValues)
            : std::vector<float>(request.initial_latents.begin(), request.initial_latents.end());
    const bool has_visual_positions = denoiser_->has_input("visual_positions");
    std::array<int32_t, 64> visual_positions{};
    std::iota(visual_positions.begin(), visual_positions.end(), 0);
    for (const auto& step : config_.schedules[steps]) {
        float time = step.time;
        auto predict = [&](std::vector<float>& embedding, std::vector<float>& clip_embedding) {
            TensorMap inputs{{"sample", {latents.data(), {1, 16, 128, 128}, DType::kFloat32}},
                             {"conditioning",
                              {embedding.data(),
                               {1, static_cast<int64_t>(embedding.size() / 3584), 3584},
                               DType::kFloat32}},
                             {"pooled", {clip_embedding.data(), {1, 768}, DType::kFloat32}},
                             {"timestep", {&time, {1}, DType::kFloat32}}};
            if (has_visual_positions) {
                inputs.emplace("visual_positions",
                               Tensor{visual_positions.data(),
                                      {static_cast<int64_t>(visual_positions.size())},
                                      DType::kInt32});
            }
            return output(denoiser_->forward(inputs), "prediction", latents.size());
        };
        auto prediction = predict(condition, pooled);
        if (guidance > 1) {
            const auto null_prediction = predict(negative, negative_pooled);
            for (size_t i = 0; i < prediction.size(); ++i)
                prediction[i] = null_prediction[i] +
                                static_cast<float>(guidance) * (prediction[i] - null_prediction[i]);
        }
        for (size_t i = 0; i < latents.size(); ++i)
            latents[i] = latents[i] + step.delta * prediction[i];
    }
    internal::ImageResult result;
    result.height = result.width = 1024;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels = output(
        decoder_->forward({{"latents", {latents.data(), {1, 16, 128, 128}, DType::kFloat32}}}),
        "image", 1024 * 1024 * 3);
    return result;
}
} // namespace trtmc::kandinsky5
