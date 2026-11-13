/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/visualcloze/runtime/pipeline.h"

#include "families/visualcloze/runtime/sampling.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace trtmc::visualcloze {
namespace {
const std::array<internal::ConfigField, 4> fields{{
    {"num_steps", internal::ConfigKind::I64, int64_t{30}, "Flow Euler steps, 1 through 1000"},
    {"guidance_scale", internal::ConfigKind::F64, 30.0, "Distilled guidance embedding scale"},
    {"seed", internal::ConfigKind::I64, int64_t{0}, "Portable posterior and initial-noise seed"},
    {"task_prompt", internal::ConfigKind::String, std::string_view{""},
     "Instruction relating the two example images"},
}};
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("visualcloze invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("visualcloze nonfinite component output");
    return result;
}
void check_text(std::string_view text) {
    for (unsigned char c : text)
        if (c > 126 || (c < 32 && c != '\t' && c != '\n' && c != '\r'))
            throw std::invalid_argument(
                "visualcloze accepts printable ASCII prompts and whitespace");
    if (text.find('<') != std::string_view::npos || text.find('>') != std::string_view::npos)
        throw std::invalid_argument("visualcloze does not accept tokenizer control tokens");
}
} // namespace
Pipeline::Pipeline(EngineLoader loader, std::unique_ptr<ITokenizer> clip,
                   std::unique_ptr<ITokenizer> text, RuntimeConfig config)
    : loader_(std::move(loader)), clip_(std::move(clip)), text_(std::move(text)),
      config_(std::move(config)) {
    if (!loader_ || !clip_ || !text_ || config_.height != 384 || config_.width != 384 ||
        config_.text_tokens != 512 || config_.schedules.size() != 1001 ||
        !std::isfinite(config_.vae_scale) || config_.vae_scale <= 0 ||
        !std::isfinite(config_.vae_shift))
        throw std::invalid_argument("visualcloze requires its complete fixed generation profile");
    for (size_t n = 1; n < config_.schedules.size(); ++n) {
        if (config_.schedules[n].size() != n)
            throw std::invalid_argument("visualcloze invalid schedule length");
        for (const auto& s : config_.schedules[n])
            if (!std::isfinite(s.time) || s.time < 0 || s.time > 1 || !std::isfinite(s.delta) ||
                s.delta >= 0)
                throw std::invalid_argument("visualcloze invalid schedule coefficients");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IImagesTextToImageEdit>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::ImagesTextToImageEditRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 30, seed = 0;
    double guidance = 30;
    std::string instruction;
    for (const auto& entry : config) {
        if (entry.name == "num_steps")
            steps = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "seed")
            seed = internal::config_value_as<int64_t>(entry.value);
        else if (entry.name == "guidance_scale")
            guidance = internal::config_value_as<double>(entry.value);
        else if (entry.name == "task_prompt")
            instruction = internal::config_value_as<std::string_view>(entry.value);
    }
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0 || guidance > std::numeric_limits<float>::max() ||
        instruction.empty())
        throw internal::ConfigError(
            "visualcloze requires valid steps, seed, guidance and a nonempty task_prompt");
    check_text(instruction);
    check_text(request.prompt);
    if (request.images.size() != 3 || !request.initial_latents.empty())
        throw std::invalid_argument(
            "visualcloze requires three images and does not support initial-latent replay");
    for (const auto& image : request.images)
        if (!image.data || image.height != 384 || image.width != 384 || image.channels != 3 ||
            image.format != internal::ImageFormat::UInt8 || image.byte_size != 384 * 384 * 3)
            throw std::invalid_argument("visualcloze images must be contiguous uint8 RGB 384x384");
    // The published formatter stringifies a one-element layout tuple.
    const std::string prompt =
        "('A grid layout with 2 rows and 2 columns, displaying 4 images arranged side by "
        "side.',) " +
        instruction + " The last image of the last row depicts: " + std::string(request.prompt);
    auto load = [&](const char* name) {
        auto engine = loader_(name);
        if (!engine || !engine->ok())
            throw std::runtime_error("visualcloze cannot load component");
        return engine;
    };
    auto clip_ids = clip_->encode(prompt);
    if (clip_ids.size() > 77) {
        clip_ids.resize(77);
        clip_ids.back() = config_.clip_eos;
    }
    clip_ids.resize(77, config_.clip_pad);
    auto engine = load("clip.plan");
    auto pooled = output(
        engine->forward({{"input_ids", {clip_ids.data(), {1, 77}, DType::kInt32}}}), "pooled", 768);
    engine.reset();
    auto text_ids = text_->encode(prompt);
    if (text_ids.size() > 512) {
        text_ids.resize(512);
        text_ids.back() = config_.eos;
    }
    text_ids.resize(512, config_.pad);
    engine = load("text.plan");
    auto conditioning =
        output(engine->forward({{"input_ids", {text_ids.data(), {1, 512}, DType::kInt32}}}),
               "conditioning", 512 * 4096);
    engine.reset();
    NoiseStream random(static_cast<uint64_t>(seed));
    constexpr size_t row_values = 16 * 48 * 96;
    std::vector<float> conditions(2304 * 320, 0);
    engine = load("encoder.plan");
    for (size_t row = 0; row < 2; ++row) {
        std::vector<float> image(3 * 384 * 768, -1);
        for (size_t cell = 0; cell < 2; ++cell) {
            if (row == 1 && cell == 1)
                continue;
            const auto* pixels = static_cast<const uint8_t*>(request.images[row * 2 + cell].data);
            for (size_t y = 0; y < 384; ++y)
                for (size_t x = 0; x < 384; ++x)
                    for (size_t c = 0; c < 3; ++c)
                        image[(c * 384 + y) * 768 + cell * 384 + x] =
                            (static_cast<float>(pixels[(y * 384 + x) * 3 + c]) / 255.0F) * 2.0F -
                            1.0F;
        }
        auto posterior =
            output(engine->forward({{"image", {image.data(), {1, 3, 384, 768}, DType::kFloat32}}}),
                   "posterior", row_values * 2);
        auto noise = random.normal(row_values);
        for (size_t y = 0; y < 24; ++y)
            for (size_t x = 0; x < 48; ++x) {
                const size_t token = row * 1152 + y * 48 + x;
                for (size_t c = 0; c < 16; ++c)
                    for (size_t dy = 0; dy < 2; ++dy)
                        for (size_t dx = 0; dx < 2; ++dx) {
                            const size_t i = (c * 48 + y * 2 + dy) * 96 + x * 2 + dx;
                            const float sampled =
                                posterior[i] + posterior[row_values + i] * noise[i];
                            conditions[token * 320 + c * 4 + dy * 2 + dx] =
                                (sampled - config_.vae_shift) * config_.vae_scale;
                        }
                // Each missing-cell 8x8 pixel mask packs to 64*2*2 channels.
                if (row == 1 && x >= 24)
                    std::fill_n(conditions.begin() + token * 320 + 64, 256, 1.0F);
            }
    }
    engine.reset();
    auto latents = random.normal(2304 * 64);
    std::vector<float> model_input(2304 * 384);
    float guidance_value = static_cast<float>(guidance);
    engine = load("denoiser.plan");
    for (const auto& step : config_.schedules[steps]) {
        for (size_t token = 0; token < 2304; ++token) {
            std::copy_n(latents.begin() + token * 64, 64, model_input.begin() + token * 384);
            std::copy_n(conditions.begin() + token * 320, 320,
                        model_input.begin() + token * 384 + 64);
        }
        float time = step.time;
        auto prediction =
            output(engine->forward(
                       {{"sample", {model_input.data(), {1, 2304, 384}, DType::kFloat32}},
                        {"conditioning", {conditioning.data(), {1, 512, 4096}, DType::kFloat32}},
                        {"pooled", {pooled.data(), {1, 768}, DType::kFloat32}},
                        {"timestep", {&time, {1}, DType::kFloat32}},
                        {"guidance", {&guidance_value, {1}, DType::kFloat32}}}),
                   "prediction", latents.size());
        for (size_t i = 0; i < latents.size(); ++i)
            latents[i] += step.delta * prediction[i];
    }
    engine.reset();
    std::vector<float> query_row(row_values);
    for (size_t y = 0; y < 24; ++y)
        for (size_t x = 0; x < 48; ++x)
            for (size_t c = 0; c < 16; ++c)
                for (size_t dy = 0; dy < 2; ++dy)
                    for (size_t dx = 0; dx < 2; ++dx)
                        query_row[(c * 48 + y * 2 + dy) * 96 + x * 2 + dx] =
                            latents[(1152 + y * 48 + x) * 64 + c * 4 + dy * 2 + dx];
    engine = load("decoder.plan");
    auto decoded =
        output(engine->forward({{"latents", {query_row.data(), {1, 16, 48, 96}, DType::kFloat32}}}),
               "image", 384 * 768 * 3);
    internal::ImageResult result;
    result.height = result.width = 384;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels.reserve(384 * 384 * 3);
    for (size_t y = 0; y < 384; ++y)
        result.pixels.insert(result.pixels.end(), decoded.begin() + (y * 768 + 384) * 3,
                             decoded.begin() + (y + 1) * 768 * 3);
    return result;
}
} // namespace trtmc::visualcloze
