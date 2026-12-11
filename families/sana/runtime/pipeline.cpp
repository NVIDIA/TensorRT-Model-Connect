/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana/runtime/pipeline.h"

#include "families/sana/runtime/scheduler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
namespace trtmc::sana {
namespace {
const std::array<internal::ConfigField, 3> fields{
    {{"num_steps", internal::ConfigKind::I64, int64_t{20}, "DPM-Solver++ steps"},
     {"guidance_scale", internal::ConfigKind::F64, 4.5,
      "Classifier-free guidance; at most one disables it"},
     {"seed", internal::ConfigKind::I64, int64_t{0}, "Initial Gaussian noise seed"}}};
std::vector<float> output(const TensorMap& outputs, const char* name, size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("sana component output is invalid: " + std::string(name));
    const auto* data = static_cast<const float*>(found->second.data);
    return {data, data + count};
}
std::string normalized(std::string_view prompt) {
    std::string result(prompt);
    for (auto& c : result) {
        if (static_cast<unsigned char>(c) > 127)
            throw std::invalid_argument("sana currently accepts ASCII prompts");
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    }
    const auto whitespace = [](unsigned char c) {
        return (c >= 9 && c <= 13) || (c >= 28 && c <= 32);
    };
    size_t first = 0, last = result.size();
    while (first < last && whitespace(result[first]))
        ++first;
    while (last > first && whitespace(result[last - 1]))
        --last;
    return result.substr(first, last - first);
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> denoiser,
                   std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
                   RuntimeConfig config)
    : text_(std::move(text)), denoiser_(std::move(denoiser)), decoder_(std::move(decoder)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!text_ || !denoiser_ || !decoder_ || !text_->ok() || !denoiser_->ok() || !decoder_->ok() ||
        !tokenizer_ || config_.context_length != 300 || config_.encoder_length != 506 ||
        config_.instruction.empty() || !std::isfinite(config_.scaling_factor) ||
        config_.scaling_factor <= 0 || !std::isfinite(config_.timestep_scale) ||
        config_.timestep_scale <= 0)
        throw std::invalid_argument(
            "sana requires three engines, its tokenizer and the published geometry");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToImage>(*this, {fields.data(), fields.size()})};
}
Pipeline::Conditioning Pipeline::encode(std::string_view prompt, bool conditional) {
    auto text = normalized(prompt);
    if (conditional)
        text = config_.instruction + text;
    auto ids = tokenizer_->encode(text);
    if (ids.empty())
        ids.push_back(config_.bos_token_id);
    const auto length = conditional ? config_.encoder_length : config_.context_length;
    if (ids.size() > static_cast<size_t>(length))
        ids.resize(length);
    std::vector<int32_t> mask(length, 0);
    std::fill(mask.begin(), mask.begin() + ids.size(), 1);
    ids.resize(length, config_.pad_token_id);
    const auto values =
        output(text_->forward({{"input_ids", {ids.data(), {1, length}, DType::kInt32}},
                               {"attention_mask", {mask.data(), {1, length}, DType::kInt32}}}),
               "hidden_states", static_cast<size_t>(length) * 2304);
    Conditioning result;
    result.values.resize(300 * 2304);
    result.mask.resize(300);
    for (size_t row = 0; row < 300; ++row) {
        const auto source = row == 0 ? 0 : static_cast<size_t>(length) - 300 + row;
        result.mask[row] = mask[source];
        std::copy_n(values.data() + source * 2304, 2304, result.values.data() + row * 2304);
    }
    return result;
}
ImageResult Pipeline::run(const internal::TextToImageRequest& request,
                          internal::ConfigView supplied) {
    internal::validate_config({fields.data(), fields.size()}, supplied);
    int64_t steps = 20, seed = 0;
    double guidance = 4.5;
    for (const auto& entry : supplied) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "guidance_scale")
            guidance = internal::config_value_as<double>(entry.value);
    }
    if (steps <= 0 || steps > 1000 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max())
        throw internal::ConfigError("sana steps, seed or guidance scale is invalid");
    constexpr size_t count = 32 * 32 * 32;
    if (!request.initial_latents.empty() && request.initial_latents.size() != count)
        throw std::invalid_argument("sana initial latent shape is invalid");
    std::vector<float> latents(count);
    if (request.initial_latents.empty()) {
        std::mt19937 generator(static_cast<uint32_t>(seed));
        std::normal_distribution<float> normal(0, 1);
        for (auto& value : latents)
            value = normal(generator);
    } else {
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (const auto value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("sana initial latents must be finite");
    }
    auto conditional = encode(request.prompt, true);
    const bool guided = guidance > 1;
    auto unconditional = guided ? encode("", false) : Conditioning{};
    FlowDpmScheduler scheduler(static_cast<int32_t>(steps));
    for (size_t index = 0; index < scheduler.timesteps().size(); ++index) {
        float timestep = scheduler.timesteps()[index] * config_.timestep_scale;
        auto denoise = [&](Conditioning& condition) {
            return output(
                denoiser_->forward(
                    {{"sample", {latents.data(), {1, 32, 32, 32}, DType::kFloat32}},
                     {"timestep", {&timestep, {1}, DType::kFloat32}},
                     {"encoder_hidden_states",
                      {condition.values.data(), {1, 300, 2304}, DType::kFloat32}},
                     {"encoder_attention_mask", {condition.mask.data(), {1, 300}, DType::kInt32}}}),
                "flow", count);
        };
        auto flow = denoise(conditional);
        if (guided) {
            const auto negative = denoise(unconditional);
            for (size_t item = 0; item < count; ++item)
                flow[item] =
                    negative[item] + static_cast<float>(guidance) * (flow[item] - negative[item]);
        }
        scheduler.step(flow, latents, index);
    }
    for (auto& value : latents)
        value /= config_.scaling_factor;
    const auto pixels =
        output(decoder_->forward({{"latents", {latents.data(), {1, 32, 32, 32}, DType::kFloat32}}}),
               "image", 3 * 1024 * 1024);
    ImageResult result;
    result.height = result.width = 1024;
    result.channels = 3;
    result.pixels.resize(pixels.size());
    for (size_t index = 0; index < 1024 * 1024; ++index)
        for (size_t channel = 0; channel < 3; ++channel) {
            const float pixel = pixels[channel * 1024 * 1024 + index];
            if (!std::isfinite(pixel))
                throw std::runtime_error("sana decoder produced a non-finite pixel");
            result.pixels[3 * index + channel] = std::clamp(pixel / 2 + 0.5F, 0.0F, 1.0F);
        }
    return result;
}
} // namespace trtmc::sana
