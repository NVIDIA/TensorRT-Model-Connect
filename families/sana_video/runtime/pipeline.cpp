/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana_video/runtime/pipeline.h"

#include "families/sana_video/runtime/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <utility>

namespace trtmc::sana_video {
namespace {

constexpr std::int64_t kCaptionChannels = 2304;
constexpr std::int64_t kLatentChannels = 16;
constexpr std::size_t kMaximumCacheElements = 256 * 1024 * 1024;

std::size_t numel(const std::vector<std::int64_t>& shape,
                  std::size_t maximum = kMaximumCacheElements) {
    std::size_t total = 1;
    for (const auto dim : shape) {
        if (dim <= 0 || static_cast<std::uint64_t>(dim) > maximum / total)
            throw std::invalid_argument("invalid SANA-Video tensor shape");
        total *= static_cast<std::size_t>(dim);
    }
    return total;
}

std::int64_t size_field(const nlohmann::json& root, const char* key, std::int64_t limit) {
    const auto& value = root.at(key);
    if (!value.is_number_integer() || value < 1 || value > limit)
        throw std::invalid_argument(std::string("invalid SANA-Video geometry field: ") + key);
    return value.get<std::int64_t>();
}

void require_io(const ITrtModule& plan, const std::string& name,
                const std::vector<std::int64_t>& shape, bool input, DType dtype = DType::kFloat32) {
    const bool present = input ? plan.has_input(name) : plan.has_output(name);
    if (!present || plan.tensor_shape(name) != shape || plan.tensor_dtype(name) != dtype)
        throw std::invalid_argument("SANA-Video plan I/O does not match the bundle: " + name);
}

void require_finite(const float* data, std::size_t size) {
    if (!std::all_of(data, data + size, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("SANA-Video tensor contains non-finite data");
}

std::vector<float> frame_tensor(const TensorMap& output, const std::string& name,
                                const std::vector<std::int64_t>& shape) {
    const auto& view = output.at(name);
    if (view.shape != shape || view.dtype != DType::kFloat32 || !view.data)
        throw std::runtime_error("SANA-Video engine output has an invalid shape or type: " + name);
    const auto* values = static_cast<const float*>(view.data);
    const std::size_t count = numel(shape);
    require_finite(values, count);
    return {values, values + count};
}

} // namespace

std::vector<std::int64_t> Geometry::latent_shape() const {
    return {1, kLatentChannels, (frames - 1) / 4 + 1, height / 8, width / 8};
}

Geometry parse_geometry(std::string_view json) {
    if (json.find('\0') != std::string_view::npos)
        throw std::invalid_argument("SANA-Video runtime JSON contains a raw NUL byte");
    const auto root = nlohmann::json::parse(json);
    Geometry geometry{size_field(root, "height", 832),
                      size_field(root, "width", 832),
                      size_field(root, "frames", 121),
                      size_field(root, "text_length", 300),
                      size_field(root, "encoder_length", 4096),
                      root.at("instruction").get<std::string>(),
                      {}};
    if (geometry.height % 16 != 0 || geometry.width % 16 != 0 ||
        geometry.height * geometry.width > 480 * 832 || (geometry.frames - 1) % 4 != 0 ||
        geometry.text_length < 2 || geometry.encoder_length < geometry.text_length ||
        geometry.instruction.empty() || geometry.instruction.size() > 4096)
        throw std::invalid_argument("inconsistent SANA-Video bundle geometry");

    const auto& caches = root.at("vae_cache");
    if (!caches.is_array() || caches.size() != 32)
        throw std::invalid_argument("SANA-Video requires 32 VAE cache tensors");
    for (const auto& entry : caches) {
        const auto name = entry.at("name").get<std::string>();
        const auto& declared_shape = entry.at("shape");
        if (!declared_shape.is_array() || declared_shape.size() != 5)
            throw std::invalid_argument("invalid SANA-Video VAE cache rank");
        std::vector<std::int64_t> shape;
        for (const auto& extent : declared_shape) {
            if (!extent.is_number_integer())
                throw std::invalid_argument("SANA-Video VAE cache extent must be an integer");
            const auto value = extent.get<std::uint64_t>();
            if (value == 0 || value > 832)
                throw std::invalid_argument("invalid SANA-Video VAE cache extent");
            shape.push_back(static_cast<std::int64_t>(value));
        }
        if (name != "cache_" + std::to_string(geometry.caches.size()) || shape[0] != 1 ||
            shape[2] != 2 || shape[1] > 384 || shape[3] > geometry.height ||
            shape[4] > geometry.width)
            throw std::invalid_argument("invalid SANA-Video VAE cache layout");
        numel(shape);
        geometry.caches.push_back({name, std::move(shape)});
    }
    return geometry;
}

Pipeline::Pipeline(ModuleLoader loader, Tokenizer tokenizer, Geometry geometry)
    : load_(std::move(loader)), tokenizer_(std::move(tokenizer)), geometry_(std::move(geometry)) {
    using internal::ConfigKind;
    fields_ = {
        {"num_steps", ConfigKind::I64, std::int64_t{50},
         "Flow DPM-Solver inference steps in [1, 132]"},
        {"guidance_scale", ConfigKind::F64, 6.0, "Classifier-free guidance scale"},
        {"negative_prompt", ConfigKind::String, std::string_view{}, "Negative prompt for guidance"},
        {"seed", ConfigKind::I64, std::int64_t{0}, "Seed for generated initial latents"},
        {"fps", ConfigKind::F64, 16.0, "Frame timestamp rate"},
        {"height", ConfigKind::I64, geometry_.height, "Bundle height"},
        {"width", ConfigKind::I64, geometry_.width, "Bundle width"},
        {"num_frames", ConfigKind::I64, geometry_.frames, "Bundle frame count"},
    };
    // Check each stage at load without keeping disjoint execution phases resident.
    validate_plans();
}

void Pipeline::validate_plans() const {
    const auto shape = geometry_.latent_shape();
    {
        const auto plan = load_("encoder.plan");
        require_io(*plan, "token_ids", {1, geometry_.encoder_length}, true, DType::kInt32);
        require_io(*plan, "text_embeddings", {1, geometry_.encoder_length, kCaptionChannels},
                   false);
    }
    {
        const auto plan = load_("denoiser.plan");
        require_io(*plan, "latents", shape, true);
        require_io(*plan, "prompt_embeddings", {1, geometry_.text_length, kCaptionChannels}, true);
        require_io(*plan, "prompt_bias", {1, 1, 1, geometry_.text_length}, true);
        require_io(*plan, "timestep", {1, 1}, true);
        require_io(*plan, "velocity", shape, false);
    }
    for (bool first : {true, false}) {
        if (!first && geometry_.frames == 1)
            break;
        const auto plan = load_(first ? "decoder_first.plan" : "decoder_next.plan");
        require_io(*plan, "latent_frame", {1, kLatentChannels, 1, shape[3], shape[4]}, true);
        require_io(*plan, "frames", {1, 3, first ? 1 : 4, geometry_.height, geometry_.width},
                   false);
        for (const auto& cache : geometry_.caches) {
            if (!first)
                require_io(*plan, cache.name + "_in", cache.shape, true);
            require_io(*plan, cache.name + "_out", cache.shape, false);
        }
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields_.data(), fields_.size()})};
}

Pipeline::Prompt Pipeline::encode(ITrtModule& encoder, std::string_view input,
                                  bool with_instruction) const {
    std::string prompt = normalize_prompt(input);
    if (with_instruction)
        prompt = geometry_.instruction + prompt;
    auto ids = tokenizer_.encode(prompt);
    const auto limit = static_cast<std::size_t>(with_instruction ? geometry_.encoder_length
                                                                 : geometry_.text_length);
    const auto kept = std::min(limit, ids.size());
    ids.resize(static_cast<std::size_t>(geometry_.encoder_length), 0);
    if (kept < ids.size())
        std::fill(ids.begin() + static_cast<std::ptrdiff_t>(kept), ids.end(), 0);
    TensorMap inputs{{"token_ids", {ids.data(), {1, geometry_.encoder_length}, DType::kInt32}}};
    const auto out = frame_tensor(encoder.forward(inputs), "text_embeddings",
                                  {1, geometry_.encoder_length, kCaptionChannels});
    Prompt result;
    const auto length = static_cast<std::size_t>(geometry_.text_length);
    result.embeddings.resize(length * kCaptionChannels);
    result.bias.resize(length);
    for (std::size_t index = 0; index < length; ++index) {
        const std::size_t source = index == 0 ? 0 : limit - length + index;
        const auto begin = out.data() + source * kCaptionChannels;
        std::copy_n(begin, kCaptionChannels, result.embeddings.data() + index * kCaptionChannels);
        result.bias[index] = source < kept ? 0.0F : -10000.0F;
    }
    return result;
}

void Pipeline::denoise(std::vector<float>& latents, Prompt& positive, Prompt& negative,
                       FlowScheduler& scheduler, int steps, double guidance) const {
    auto module = load_("denoiser.plan");
    const auto shape = geometry_.latent_shape();
    auto predict = [&](Prompt& prompt, float timestep) {
        TensorMap inputs{
            {"latents", {latents.data(), shape, DType::kFloat32}},
            {"prompt_embeddings",
             {prompt.embeddings.data(),
              {1, geometry_.text_length, kCaptionChannels},
              DType::kFloat32}},
            {"prompt_bias",
             {prompt.bias.data(), {1, 1, 1, geometry_.text_length}, DType::kFloat32}},
            {"timestep", {&timestep, {1, 1}, DType::kFloat32}},
        };
        return frame_tensor(module->forward(inputs), "velocity", shape);
    };
    for (int index = 0; index < steps; ++index) {
        const float timestep = static_cast<float>(scheduler.timestep());
        auto velocity = predict(positive, timestep);
        if (guidance > 1.0) {
            const auto unconditioned = predict(negative, timestep);
            for (std::size_t i = 0; i < velocity.size(); ++i)
                velocity[i] = guided_velocity(unconditioned[i], velocity[i], guidance);
        }
        require_finite(velocity.data(), velocity.size());
        scheduler.advance(latents, velocity);
        require_finite(latents.data(), latents.size());
    }
}

ImageResult Pipeline::decode(const std::vector<float>& latents) const {
    const auto latent_shape = geometry_.latent_shape();
    const auto latent_plane = static_cast<std::size_t>(latent_shape[3] * latent_shape[4]);
    const auto image_plane = static_cast<std::size_t>(geometry_.height * geometry_.width);
    std::vector<float> latent_frame(kLatentChannels * latent_plane);
    std::vector<std::vector<float>> caches(geometry_.caches.size());

    ImageResult result;
    result.width = static_cast<std::int32_t>(geometry_.width);
    result.height = static_cast<std::int32_t>(geometry_.height);
    result.num_frames = static_cast<std::int32_t>(geometry_.frames);
    result.channels = 3;
    result.pixels.resize(static_cast<std::size_t>(geometry_.frames) * image_plane * 3);
    std::unique_ptr<ITrtModule> decoder;
    for (std::int64_t t = 0; t < latent_shape[2]; ++t) {
        if (t == 0)
            decoder = load_("decoder_first.plan");
        else if (t == 1)
            decoder = load_("decoder_next.plan");
        const std::int64_t count = t == 0 ? 1 : 4;
        const std::int64_t first_frame = t == 0 ? 0 : 4 * (t - 1) + 1;
        for (std::int64_t channel = 0; channel < kLatentChannels; ++channel) {
            const auto* source = latents.data() + (channel * latent_shape[2] + t) * latent_plane;
            std::copy_n(source, latent_plane, latent_frame.data() + channel * latent_plane);
        }
        TensorMap input{{"latent_frame",
                         {latent_frame.data(),
                          {1, kLatentChannels, 1, latent_shape[3], latent_shape[4]},
                          DType::kFloat32}}};
        if (t > 0) {
            for (std::size_t i = 0; i < geometry_.caches.size(); ++i) {
                const auto& cache = geometry_.caches[i];
                input.emplace(cache.name + "_in",
                              Tensor{caches[i].data(), cache.shape, DType::kFloat32});
            }
        }
        const auto output = decoder->forward(input);
        const auto pixels =
            frame_tensor(output, "frames", {1, 3, count, geometry_.height, geometry_.width});
        for (std::size_t i = 0; i < geometry_.caches.size(); ++i) {
            const auto& cache = geometry_.caches[i];
            if (t + 1 < latent_shape[2])
                caches[i] = frame_tensor(output, cache.name + "_out", cache.shape);
        }
        for (std::int64_t frame = 0; frame < count; ++frame) {
            for (std::size_t pixel = 0; pixel < image_plane; ++pixel) {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const float value = pixels[(channel * count + frame) * image_plane + pixel];
                    result.pixels[((first_frame + frame) * image_plane + pixel) * 3 + channel] =
                        std::clamp(value * 0.5F + 0.5F, 0.0F, 1.0F);
                }
            }
        }
    }
    return result;
}

internal::VideoResult Pipeline::run(const internal::TextToVideoRequest& request,
                                    internal::ConfigView config) {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    const auto input_steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto fps = *internal::config_get<double>(config, fields, "fps");
    if (input_steps < 1 || input_steps > kMaxInferenceSteps || seed < 0 ||
        seed > std::numeric_limits<std::uint32_t>::max())
        throw internal::ConfigError("SANA-Video steps or seed out of range");
    if (!std::isfinite(guidance) || guidance < 0 || guidance > 100 || !std::isfinite(fps) ||
        fps < 1e-6 || fps > 240)
        throw internal::ConfigError("SANA-Video guidance_scale or fps out of range");
    if (*internal::config_get<std::int64_t>(config, fields, "height") != geometry_.height ||
        *internal::config_get<std::int64_t>(config, fields, "width") != geometry_.width ||
        *internal::config_get<std::int64_t>(config, fields, "num_frames") != geometry_.frames)
        throw internal::ConfigError("SANA-Video geometry is fixed by the bundle");

    FlowScheduler scheduler(static_cast<int>(input_steps));
    std::vector<float> latents(numel(geometry_.latent_shape()));
    if (request.initial_latents.empty()) {
        std::mt19937 generator(static_cast<std::uint32_t>(seed));
        std::normal_distribution<float> normal;
        for (auto& latent : latents)
            latent = normal(generator);
    } else {
        if (request.initial_latents.size() != latents.size())
            throw std::invalid_argument("SANA-Video initial_latents has an incorrect size");
        require_finite(request.initial_latents.data(), latents.size());
        std::copy_n(request.initial_latents.data(), latents.size(), latents.data());
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto start = std::chrono::steady_clock::now();
    Prompt positive;
    Prompt negative;
    {
        auto encoder = load_("encoder.plan");
        positive = encode(*encoder, request.prompt, true);
        if (guidance > 1.0) {
            const auto text =
                *internal::config_get<std::string_view>(config, fields, "negative_prompt");
            negative = encode(*encoder, text, false);
        }
    }
    denoise(latents, positive, negative, scheduler, static_cast<int>(input_steps), guidance);
    internal::VideoResult result;
    result.frames = decode(latents);
    result.timestamps_seconds.resize(static_cast<std::size_t>(geometry_.frames));
    for (std::size_t i = 0; i < result.timestamps_seconds.size(); ++i)
        result.timestamps_seconds[i] = static_cast<double>(i) / fps;
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace trtmc::sana_video
