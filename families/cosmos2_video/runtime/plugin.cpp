/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cosmos2_video/runtime/noise.h"
#include "families/cosmos2_video/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::cosmos2_video {
namespace {
std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || !found->length)
        throw std::runtime_error(std::string("Cosmos Predict2 bundle lacks ") + name);
    return reader.read_section(name);
}
template <typename T>
Tensor tensor(std::vector<T>& values, std::initializer_list<int64_t> shape,
              DType dtype = DType::kFloat32) {
    Tensor result;
    result.data = values.data();
    result.shape = shape;
    result.dtype = dtype;
    return result;
}
std::vector<float> output(const TensorMap& outputs, const char* name, std::size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error(std::string("Invalid Cosmos Predict2 output ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    std::vector<float> result(data, data + count);
    for (auto value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite Cosmos Predict2 engine output");
    return result;
}

class Pipeline final : public internal::IModel, public internal::IInitialImageTextToVideo {
  public:
    Pipeline(std::vector<std::unique_ptr<ITrtModule>> modules,
             std::unique_ptr<ITokenizer> tokenizer, nlohmann::json cfg)
        : modules_(std::move(modules)), tokenizer_(std::move(tokenizer)), cfg_(std::move(cfg)),
          fields_{{"num_steps", internal::ConfigKind::I64, internal::ConfigValue{int64_t{2}},
                   "Flow-matching steps (2 through 32)"},
                  {"seed", internal::ConfigKind::I64, internal::ConfigValue{int64_t{0}},
                   "Family Gaussian stream seed"},
                  {"guidance_scale", internal::ConfigKind::F64, internal::ConfigValue{1.0},
                   "Cosmos classifier-free guidance"},
                  {"negative_prompt", internal::ConfigKind::String,
                   internal::ConfigValue{std::string_view{}},
                   "Negative text when guidance exceeds one"}} {}
    const char* task() const noexcept override { return "initial_image_text_to_video"; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IInitialImageTextToVideo>(
            *this, {fields_.data(), fields_.size()})};
    }
    std::vector<float> encode(std::string_view prompt) {
        auto tokens = tokenizer_->encode(std::string(prompt));
        if (tokens.size() > 64)
            throw std::invalid_argument(
                "Cosmos Predict2 prompt exceeds its built 64-token profile");
        std::vector<int32_t> ids(64, 0), valid(64, 0);
        std::copy(tokens.begin(), tokens.end(), ids.begin());
        std::fill_n(valid.begin(), tokens.size(), 1);
        return output(
            modules_[0]->forward({{"input_ids", tensor(ids, {1, 64}, DType::kInt32)},
                                  {"attention_mask", tensor(valid, {1, 64}, DType::kInt32)}}),
            "context", 64 * 1024);
    }
    internal::VideoResult run(const internal::InitialImageTextToVideoRequest& request,
                              internal::ConfigView config) override {
        const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
        internal::validate_config(fields, config);
        const auto steps = *internal::config_get<int64_t>(config, fields, "num_steps");
        const auto seed = *internal::config_get<int64_t>(config, fields, "seed");
        const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
        const auto negative =
            *internal::config_get<std::string_view>(config, fields, "negative_prompt");
        if (steps < 2 || steps > 32 || seed < 0 || seed > std::numeric_limits<uint32_t>::max() ||
            !std::isfinite(guidance) || guidance < 0 || guidance > 16)
            throw std::invalid_argument("Invalid Cosmos Predict2 sampling configuration");
        const auto& image = request.initial_image;
        const bool bytes = image.format == internal::ImageFormat::UInt8;
        if (!image.data || image.height != 128 || image.width != 128 || image.channels != 3 ||
            (image.format != internal::ImageFormat::UInt8 &&
             image.format != internal::ImageFormat::Float32) ||
            image.byte_size != 128 * 128 * 3 * (bytes ? sizeof(uint8_t) : sizeof(float)))
            throw std::invalid_argument("Cosmos Predict2 requires one 128x128 RGB image");
        constexpr int side = 16, latent_frames = 2, channels = 16;
        constexpr std::size_t count = channels * latent_frames * side * side;
        std::vector<float> pixels(3 * 5 * 128 * 128);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 128; ++y)
                for (int x = 0; x < 128; ++x) {
                    const auto index = (y * 128 + x) * 3 + c;
                    const float value =
                        bytes ? static_cast<const uint8_t*>(image.data)[index] / 255.0F
                              : static_cast<const float*>(image.data)[index];
                    if (!std::isfinite(value) || value < 0 || value > 1)
                        throw std::invalid_argument(
                            "Cosmos Predict2 image values must be finite in [0,1]");
                    for (int f = 0; f < 5; ++f)
                        pixels[((c * 5 + f) * 128 + y) * 128 + x] = value * 2 - 1;
                }
        auto context = encode(request.prompt);
        std::vector<float> negative_context;
        if (guidance > 1)
            negative_context = encode(negative);
        const auto encoded =
            modules_[1]->forward({{"pixels", tensor(pixels, {1, 3, 5, 128, 128})}});
        auto mean = output(encoded, "mean", count), stddev = output(encoded, "std", count);
        auto random = gaussian(static_cast<uint32_t>(seed), 2 * count);
        std::vector<float> conditioning(count), latents(count),
            condition_mask(latent_frames * side * side, 0);
        std::fill_n(condition_mask.begin(), side * side, 1);
        const auto means = cfg_.at("latents_mean").get<std::vector<float>>();
        const auto stds = cfg_.at("latents_std").get<std::vector<float>>();
        const float sigma_data = cfg_.at("sigma_data"), sigma_max = cfg_.at("sigma_max");
        for (std::size_t j = 0; j < count; ++j) {
            const auto c = j / (latent_frames * side * side);
            conditioning[j] = (mean[j] + stddev[j] * random[j] - means[c]) / stds[c] * sigma_data;
            latents[j] = random[count + j] * sigma_max;
        }
        const auto schedule =
            cfg_.at("schedules").at(std::to_string(steps)).get<std::vector<float>>();
        const float sigma_conditioning = cfg_.at("sigma_conditioning");
        for (int64_t step = 0; step < steps; ++step) {
            if (schedule[step] == schedule[step + 1])
                continue;
            const float sigma = schedule[step], t = sigma / (sigma + 1);
            std::vector<float> hidden(count),
                time{sigma_conditioning / (sigma_conditioning + 1), t};
            for (std::size_t j = 0; j < count; ++j)
                hidden[j] = (j / (side * side)) % latent_frames == 0 ? conditioning[j]
                                                                     : latents[j] * (1 - t);
            auto predict = [&](std::vector<float>& text) {
                auto result =
                    output(modules_[3]->forward(
                               {{"hidden_states", tensor(hidden, {1, 16, 2, 16, 16})},
                                {"timestep", tensor(time, {1, 1, 2, 1, 1})},
                                {"encoder_hidden_states", tensor(text, {1, 64, 1024})},
                                {"condition_mask", tensor(condition_mask, {1, 1, 2, 16, 16})}}),
                           "prediction", count);
                for (std::size_t j = 0; j < count; ++j)
                    result[j] = (j / (side * side)) % latent_frames == 0
                                    ? conditioning[j]
                                    : (1 - t) * latents[j] - t * result[j];
                return result;
            };
            auto denoised = predict(context);
            if (guidance > 1) {
                auto unconditional = predict(negative_context);
                for (std::size_t j = 0; j < count; ++j)
                    denoised[j] += static_cast<float>(guidance) * (denoised[j] - unconditional[j]);
            }
            for (std::size_t j = 0; j < count; ++j)
                latents[j] += (schedule[step + 1] - sigma) * ((latents[j] - denoised[j]) / sigma);
        }
        for (std::size_t j = 0; j < count; ++j) {
            const auto c = j / (latent_frames * side * side);
            latents[j] = latents[j] * stds[c] / sigma_data + means[c];
        }
        auto decoded =
            output(modules_[2]->forward({{"latents", tensor(latents, {1, 16, 2, 16, 16})}}),
                   "video", 3 * 5 * 128 * 128);
        internal::VideoResult result;
        result.frames.height = 128;
        result.frames.width = 128;
        result.frames.channels = 3;
        result.frames.num_frames = 5;
        result.frames.pixels.resize(decoded.size());
        for (int f = 0; f < 5; ++f) {
            result.timestamps_seconds.push_back(f / 16.0);
            for (int y = 0; y < 128; ++y)
                for (int x = 0; x < 128; ++x)
                    for (int c = 0; c < 3; ++c)
                        result.frames.pixels[((f * 128 + y) * 128 + x) * 3 + c] = std::clamp(
                            decoded[((c * 5 + f) * 128 + y) * 128 + x] * .5F + .5F, 0.0F, 1.0F);
        }
        result.conditioned_prefix_frames = 1;
        return result;
    }

  private:
    std::vector<std::unique_ptr<ITrtModule>> modules_;
    std::unique_ptr<ITokenizer> tokenizer_;
    nlohmann::json cfg_;
    std::vector<internal::ConfigField> fields_;
};
} // namespace
} // namespace trtmc::cosmos2_video

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("cosmos2_video does not support --kv-cache-size");
    if (context.reader.info().task != "initial_image_text_to_video")
        throw std::invalid_argument(
            "Cosmos Predict2 supports fixed-profile image-conditioned video");
    const auto raw = cosmos2_video::section(context.reader, "runtime.json");
    const auto cfg = nlohmann::json::parse(raw.begin(), raw.end());
    if (cfg.at("height") != 128 || cfg.at("width") != 128 || cfg.at("frames") != 5 ||
        cfg.at("sequence_length") != 64 || cfg.at("latents_mean").size() != 16 ||
        cfg.at("latents_std").size() != 16 || cfg.at("text_width") != 1024 || cfg.at("fps") != 16 ||
        cfg.at("sigma_data") != 1.0 || cfg.at("sigma_max") != 80.0 ||
        cfg.at("sigma_conditioning") != .0001 || cfg.at("schedules").size() != 31)
        throw std::runtime_error("Invalid Cosmos Predict2 runtime profile");
    const auto means = cfg.at("latents_mean").get<std::vector<float>>();
    const auto stds = cfg.at("latents_std").get<std::vector<float>>();
    for (std::size_t i = 0; i < means.size(); ++i)
        if (!std::isfinite(means[i]) || !std::isfinite(stds[i]) || stds[i] <= 0)
            throw std::runtime_error("Invalid Cosmos Predict2 latent normalization");
    for (int steps = 2; steps <= 32; ++steps) {
        const auto schedule =
            cfg.at("schedules").at(std::to_string(steps)).get<std::vector<float>>();
        if (schedule.size() != static_cast<std::size_t>(steps + 1))
            throw std::runtime_error("Invalid Cosmos Predict2 scheduler length");
        float previous = std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < schedule.size(); ++i) {
            const auto sigma = schedule[i];
            if (!std::isfinite(sigma) || sigma <= 0 || sigma > previous ||
                (i > 0 && i + 1 < schedule.size() && sigma == previous))
                throw std::runtime_error("Invalid Cosmos Predict2 scheduler sigma");
            previous = sigma;
        }
    }
    std::vector<std::unique_ptr<ITrtModule>> modules;
    for (const auto* name :
         {"text.plan", "vae_encoder.plan", "vae_decoder.plan", "denoiser.plan"}) {
        const auto plan = cosmos2_video::section(context.reader, name);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Cosmos Predict2 engine failed: ") + name);
        modules.push_back(std::move(module));
    }
    const auto token_bytes = cosmos2_video::section(context.reader, "tokenizer.json");
    auto tokenizer = CreateUnigramTokenizer(token_bytes.data(), token_bytes.size(), true,
                                            cfg.at("text_vocab_size").get<std::size_t>());
    return new cosmos2_video::Pipeline(std::move(modules), std::move(tokenizer), cfg);
}
