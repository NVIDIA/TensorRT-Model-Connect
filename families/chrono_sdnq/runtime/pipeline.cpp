/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/chrono_sdnq/runtime/pipeline.h"

#include "families/chrono_sdnq/runtime/sampling.h"

#include <array>
#include <cctype>
#include <stdexcept>
namespace trtmc::chrono_sdnq {
namespace {
const std::array<internal::ConfigField, 3> fields{{
    {"num_steps", internal::ConfigKind::I64, int64_t{50},
     "UniPC steps, 1 through 1000 with a unique initial timestep"},
    {"guidance_scale", internal::ConfigKind::F64, 2.5,
     "Classifier-free guidance; at most one disables it"},
    {"seed", internal::ConfigKind::I64, int64_t{0}, "Portable initial Gaussian noise seed"},
}};
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error("chrono_sdnq invalid component output");
    const auto* p = static_cast<const float*>(found->second.data);
    std::vector<float> result(p, p + count);
    for (float value : result)
        if (!std::isfinite(value))
            throw std::runtime_error("chrono_sdnq nonfinite component output");
    return result;
}
std::string clean(std::string_view text) {
    if (text.size() > 16 * 1024)
        throw std::invalid_argument("chrono_sdnq prompt exceeds 16384 bytes");
    std::string result;
    bool whitespace = false;
    for (unsigned char c : text) {
        if (c > 126 || (c < 32 && c != '\t' && c != '\n' && c != '\r') || c == '<' || c == '>' ||
            c == '&')
            throw std::invalid_argument(
                "chrono_sdnq accepts printable ASCII without HTML entities or tokenizer controls");
        if (std::isspace(c))
            whitespace = !result.empty();
        else {
            if (whitespace)
                result.push_back(' ');
            result.push_back(static_cast<char>(c));
            whitespace = false;
        }
    }
    return result;
}
} // namespace
Pipeline::Pipeline(EngineLoader loader, std::unique_ptr<ITokenizer> tokenizer, RuntimeConfig config)
    : loader_(std::move(loader)), tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!loader_ || !tokenizer_ || config_.height != 224 || config_.width != 224 ||
        config_.frames != 5 || config_.text_tokens != 512 || config_.schedules.size() != 1001 ||
        config_.image_mean.size() != 3 || config_.image_std.size() != 3 || config_.eos < 0 ||
        config_.pad < 0)
        throw std::invalid_argument("chrono_sdnq requires its complete fixed image-edit profile");
    for (size_t c = 0; c < 3; ++c)
        if (!std::isfinite(config_.image_mean[c]) || !std::isfinite(config_.image_std[c]) ||
            config_.image_std[c] <= 0)
            throw std::invalid_argument("chrono_sdnq invalid image normalization");
    for (size_t n = 1; n < config_.schedules.size(); ++n) {
        const auto& s = config_.schedules[n];
        if (s.time.size() != n || s.sigma.size() != n + 1 || s.sigma.back() != 0)
            throw std::invalid_argument("chrono_sdnq invalid schedule lengths");
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(s.time[i]) || s.time[i] < 0 || s.time[i] > 1000 ||
                !std::isfinite(s.sigma[i]) || s.sigma[i] <= 0 || s.sigma[i] >= 1 ||
                s.sigma[i + 1] >= s.sigma[i])
                throw std::invalid_argument("chrono_sdnq invalid schedule values");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {
        internal::bind<internal::IImagesTextToImageEdit>(*this, {fields.data(), fields.size()})};
}
internal::ImageResult Pipeline::run(const internal::ImagesTextToImageEditRequest& request,
                                    internal::ConfigView config) {
    internal::validate_config({fields.data(), fields.size()}, config);
    int64_t steps = 50, seed = 0;
    double guidance = 2.5;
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
        throw internal::ConfigError("chrono_sdnq invalid steps, seed or guidance");
    const auto& schedule = config_.schedules[steps];
    if (!has_unique_initial_timestep(schedule.time))
        throw internal::ConfigError("chrono_sdnq num_steps produces a duplicate initial timestep");
    const auto prompt = clean(request.prompt);
    if (request.images.size() != 1)
        throw std::invalid_argument("chrono_sdnq requires one source image");
    const auto& image = request.images[0];
    if (!image.data || image.height != 224 || image.width != 224 || image.channels != 3 ||
        image.format != internal::ImageFormat::UInt8 || image.byte_size != 224 * 224 * 3)
        throw std::invalid_argument("chrono_sdnq requires contiguous uint8 RGB 224x224");
    constexpr size_t count = 16 * 2 * 28 * 28;
    std::vector<float> latents;
    if (request.initial_latents.empty())
        latents = NoiseStream(static_cast<uint64_t>(seed)).normal(count);
    else {
        if (request.initial_latents.size() != count)
            throw std::invalid_argument("chrono_sdnq replay requires NCTHW [1,16,2,28,28]");
        latents.assign(request.initial_latents.begin(), request.initial_latents.end());
        for (float value : latents)
            if (!std::isfinite(value))
                throw std::invalid_argument("chrono_sdnq replay must be finite");
    }
    auto load = [&](const char* name) {
        auto engine = loader_(name);
        if (!engine || !engine->ok())
            throw std::runtime_error("chrono_sdnq cannot load component");
        return engine;
    };
    auto engine = load("text.plan");
    auto encode = [&](const std::string& text) {
        auto ids = tokenizer_->encode(text);
        if (ids.size() > 512) {
            ids.resize(512);
            ids.back() = config_.eos;
        }
        std::vector<int32_t> mask(ids.size(), 1);
        ids.resize(512, config_.pad);
        mask.resize(512, 0);
        return output(engine->forward({{"input_ids", {ids.data(), {1, 512}, DType::kInt32}},
                                       {"attention_mask", {mask.data(), {1, 512}, DType::kInt32}}}),
                      "conditioning", 512 * 4096);
    };
    auto conditioning = encode(prompt);
    auto negative = guidance > 1 ? encode("") : std::vector<float>{};
    engine.reset();
    std::vector<float> clip_pixels(3 * 224 * 224), vae_pixels(clip_pixels.size());
    const auto* pixels = static_cast<const uint8_t*>(image.data);
    for (size_t y = 0; y < 224; ++y)
        for (size_t x = 0; x < 224; ++x)
            for (size_t c = 0; c < 3; ++c) {
                const size_t i = (c * 224 + y) * 224 + x;
                const float value = static_cast<float>(pixels[(y * 224 + x) * 3 + c]) / 255.0F;
                clip_pixels[i] = (value - config_.image_mean[c]) / config_.image_std[c];
                vae_pixels[i] = value * 2.0F - 1.0F;
            }
    engine = load("image.plan");
    auto image_features = output(
        engine->forward({{"pixels", {clip_pixels.data(), {1, 3, 224, 224}, DType::kFloat32}}}),
        "image_features", 257 * 1280);
    engine.reset();
    engine = load("encoder.plan");
    auto encoded =
        output(engine->forward({{"image", {vae_pixels.data(), {1, 3, 224, 224}, DType::kFloat32}}}),
               "image_condition", count);
    std::vector<float> image_condition(20 * 2 * 28 * 28, 0);
    for (size_t c = 0; c < 4; ++c)
        std::fill_n(image_condition.begin() + c * 2 * 28 * 28, 28 * 28, 1.0F);
    std::copy(encoded.begin(), encoded.end(), image_condition.begin() + 4 * 2 * 28 * 28);
    engine.reset();
    engine = load("denoiser.plan");
    UniPCFlowState scheduler;
    scheduler.sigmas = schedule.sigma;
    scheduler.timesteps = schedule.time;
    std::vector<float> next(count);
    for (size_t step = 0; step < static_cast<size_t>(steps); ++step) {
        float time = scheduler.timesteps[step];
        auto predict = [&](std::vector<float>& text) {
            return output(
                engine->forward(
                    {{"sample", {latents.data(), {1, 16, 2, 28, 28}, DType::kFloat32}},
                     {"image_condition",
                      {image_condition.data(), {1, 20, 2, 28, 28}, DType::kFloat32}},
                     {"conditioning", {text.data(), {1, 512, 4096}, DType::kFloat32}},
                     {"image_features", {image_features.data(), {1, 257, 1280}, DType::kFloat32}},
                     {"timestep", {&time, {1}, DType::kFloat32}}}),
                "prediction", count);
        };
        auto prediction = predict(conditioning);
        if (guidance > 1) {
            auto null = predict(negative);
            for (size_t i = 0; i < count; ++i)
                prediction[i] = null[i] + static_cast<float>(guidance) * (prediction[i] - null[i]);
        }
        scheduler.step(prediction.data(), latents.data(), next.data(), count,
                       static_cast<int32_t>(step));
        latents.swap(next);
    }
    engine.reset();
    engine = load("decoder.plan");
    internal::ImageResult result;
    result.height = result.width = 224;
    result.channels = 3;
    result.num_frames = 1;
    result.pixels = output(
        engine->forward({{"latents", {latents.data(), {1, 16, 2, 28, 28}, DType::kFloat32}}}),
        "image", 224 * 224 * 3);
    return result;
}
} // namespace trtmc::chrono_sdnq
