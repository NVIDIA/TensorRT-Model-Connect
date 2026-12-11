/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/allegro/runtime/pipeline.h"

#include "families/allegro/runtime/sampling.h"
#include "families/allegro/runtime/torch_random.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::allegro {
namespace {

using internal::ConfigError;
using internal::ConfigKind;

constexpr int kTokens = 512;
constexpr int kTextWidth = 4096;
constexpr int kLatentChannels = 4;
constexpr int kTemporalScale = 4, kSpatialScale = 8;
constexpr float kVaeScale = 0.13F;
constexpr const char* kEncoder = "text_encoder.plan";
constexpr const char* kTransformer = "transformer.plan";
constexpr const char* kVae = "vae.plan";

const std::vector<std::int64_t> kIdsShape{1, kTokens};
const std::vector<std::int64_t> kBiasShape{1, 1, 1, kTokens};
const std::vector<std::int64_t> kTextShape{1, kTokens, kTextWidth};
const std::vector<std::int64_t> kTimeShape{1, 1, 256};
const std::vector<std::int64_t> kTileShape{1, kLatentChannels, kTileFrames / kTemporalScale,
                                           kTileSide / kSpatialScale, kTileSide / kSpatialScale};
const std::vector<std::int64_t> kTileOutputShape{1, 3, kTileFrames, kTileSide, kTileSide};

std::vector<std::int64_t> latent_shape(const Geometry& g) {
    return {1, kLatentChannels, g.frames / kTemporalScale, g.height / kSpatialScale,
            g.width / kSpatialScale};
}

void require_binding(const ITrtModule& module, const char* name,
                     const std::vector<std::int64_t>& shape, DType type, bool input) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != type)
        throw std::invalid_argument(std::string("Allegro engine binding mismatch: ") + name);
}

std::vector<float> output(const TensorMap& values, const char* name, std::size_t count) {
    const auto& tensor = values.at(name);
    if (tensor.dtype != DType::kFloat32 || tensor.numel() != count || tensor.data == nullptr)
        throw std::runtime_error(std::string("Allegro engine output mismatch: ") + name);
    const auto* data = static_cast<const float*>(tensor.data);
    if (std::any_of(data, data + count, [](float x) { return !std::isfinite(x); }))
        throw std::runtime_error(std::string("Allegro engine output contains non-finite data: ") +
                                 name);
    return {data, data + count};
}

} // namespace

AllegroPipeline::AllegroPipeline(ModuleLoader loader, T5Tokenizer tokenizer, Geometry geometry)
    : loader_(std::move(loader)), tokenizer_(std::move(tokenizer)), geometry_(geometry) {
    {
        const auto encoder = loader_(kEncoder);
        require_binding(*encoder, "input_ids", kIdsShape, DType::kInt32, true);
        require_binding(*encoder, "attention_bias", kBiasShape, DType::kFloat32, true);
        require_binding(*encoder, "text_embeddings", kTextShape, DType::kFloat32, false);
    }
    {
        const auto dit = loader_(kTransformer);
        const auto shape = latent_shape(geometry_);
        require_binding(*dit, "hidden_states", shape, DType::kFloat32, true);
        require_binding(*dit, "encoder_hidden_states", kTextShape, DType::kFloat32, true);
        require_binding(*dit, "caption_bias", kBiasShape, DType::kFloat32, true);
        require_binding(*dit, "timestep_embedding", kTimeShape, DType::kFloat32, true);
        require_binding(*dit, "noise_pred", shape, DType::kFloat32, false);
    }
    {
        const auto vae = loader_(kVae);
        require_binding(*vae, "latents", kTileShape, DType::kFloat32, true);
        require_binding(*vae, "frames", kTileOutputShape, DType::kFloat32, false);
    }
    fields_ = {
        {"negative_prompt", ConfigKind::String, internal::ConfigValue{std::string_view{}},
         "Negative prompt for classifier-free guidance"},
        {"num_steps", ConfigKind::I64, internal::ConfigValue{std::int64_t{100}},
         "Euler ancestral denoising steps"},
        {"guidance_scale", ConfigKind::F64, internal::ConfigValue{7.5}, "Guidance weight"},
        {"seed", ConfigKind::I64, internal::ConfigValue{std::int64_t{0}}, "Noise seed"},
        {"height", ConfigKind::I64, internal::ConfigValue{std::int64_t{geometry.height}},
         "Height in pixels, fixed by the bundle"},
        {"width", ConfigKind::I64, internal::ConfigValue{std::int64_t{geometry.width}},
         "Width in pixels, fixed by the bundle"},
        {"num_frames", ConfigKind::I64, internal::ConfigValue{std::int64_t{geometry.frames}},
         "Frame count, fixed by the bundle"},
        {"fps", ConfigKind::F64, internal::ConfigValue{15.0}, "Presentation frames per second"},
    };
}

std::vector<internal::TaskInstance> AllegroPipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {fields_.data(), fields_.size()})};
}

AllegroPipeline::Conditioning AllegroPipeline::condition(ITrtModule& encoder,
                                                         std::string_view prompt) const {
    std::size_t used = 0;
    auto ids = tokenizer_.encode_padded(normalize_prompt(prompt), kTokens, used);
    std::vector<float> bias(kTokens, 0.0F);
    std::fill(bias.begin() + used, bias.end(), -10000.0F);
    const TensorMap inputs{
        {"input_ids", Tensor{ids.data(), kIdsShape, DType::kInt32}},
        {"attention_bias", Tensor{bias.data(), kBiasShape, DType::kFloat32}},
    };
    auto embedding = output(encoder.forward(inputs), "text_embeddings", kTokens * kTextWidth);
    return {std::move(embedding), std::move(bias)};
}

ImageResult AllegroPipeline::decode(const std::vector<float>& latents) const {
    const auto& [frames, height, width] = geometry_;
    const auto latent_frames = frames / kTemporalScale;
    const auto latent_height = height / kSpatialScale;
    const auto latent_width = width / kSpatialScale;
    const int count_t = 1 + (frames - kTileFrames) / kStrideFrames;
    const int count_h = 1 + (height - kTileSide) / kStrideHeight;
    const int count_w = 1 + (width - kTileSide) / kStrideWidth;
    const int tile_t = kTileFrames / kTemporalScale, tile_s = kTileSide / kSpatialScale;
    auto vae = loader_(kVae);
    ImageResult result;
    result.num_frames = frames;
    result.height = height;
    result.width = width;
    result.channels = 3;
    result.pixels.assign(static_cast<std::size_t>(frames) * height * width * 3, 0.0F);
    std::vector<float> tile(kLatentChannels * tile_t * tile_s * tile_s);
    for (int t = 0; t < count_t; ++t) {
        for (int h = 0; h < count_h; ++h) {
            for (int w = 0; w < count_w; ++w) {
                const int frame_start = t * kStrideFrames;
                const int row_start = h * kStrideHeight;
                const int column_start = w * kStrideWidth;
                auto next = tile.begin();
                for (int c = 0; c < kLatentChannels; ++c) {
                    for (int f = 0; f < tile_t; ++f) {
                        for (int y = 0; y < tile_s; ++y) {
                            const auto source =
                                (((c * latent_frames + frame_start / kTemporalScale + f) *
                                      latent_height +
                                  row_start / kSpatialScale + y) *
                                 latent_width) +
                                column_start / kSpatialScale;
                            next = std::transform(latents.begin() + source,
                                                  latents.begin() + source + tile_s, next,
                                                  [](float value) { return value / kVaeScale; });
                        }
                    }
                }
                const TensorMap inputs{
                    {"latents", Tensor{tile.data(), kTileShape, DType::kFloat32}}};
                const auto decoded =
                    output(vae->forward(inputs), "frames", 3 * kTileFrames * kTileSide * kTileSide);
                for (int f = 0; f < kTileFrames; ++f) {
                    const float wt =
                        blend_weight(f, t, count_t, kTileFrames, kTileFrames - kStrideFrames);
                    for (int y = 0; y < kTileSide; ++y) {
                        const float wh =
                            blend_weight(y, h, count_h, kTileSide, kTileSide - kStrideHeight);
                        for (int x = 0; x < kTileSide; ++x) {
                            const float ww =
                                blend_weight(x, w, count_w, kTileSide, kTileSide - kStrideWidth);
                            const auto pixel =
                                (((f + frame_start) * height + y + row_start) * width + x +
                                 column_start) *
                                3;
                            for (int c = 0; c < 3; ++c) {
                                const auto index =
                                    ((c * kTileFrames + f) * kTileSide + y) * kTileSide + x;
                                result.pixels[pixel + c] += decoded[index] * wt * wh * ww;
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto& value : result.pixels) {
        if (!std::isfinite(value))
            throw std::runtime_error("Allegro tile blending produced non-finite video");
        value = std::clamp(0.5F * value + 0.5F, 0.0F, 1.0F);
    }
    return result;
}

internal::VideoResult AllegroPipeline::run(const internal::TextToVideoRequest& request,
                                           internal::ConfigView config) {
    const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
    internal::validate_config(fields, config);
    const auto get_int = [&](std::string_view name) {
        return *internal::config_get<std::int64_t>(config, fields, name);
    };
    const auto get_double = [&](std::string_view name) {
        return *internal::config_get<double>(config, fields, name);
    };
    const auto steps = get_int("num_steps");
    const auto seed = get_int("seed");
    const auto guidance = get_double("guidance_scale");
    const auto fps = get_double("fps");
    if (steps < 1 || steps > 1000 || seed < 0 || seed > std::numeric_limits<std::uint32_t>::max() ||
        !std::isfinite(guidance) || guidance < 0.0 || guidance > 100.0 || !std::isfinite(fps) ||
        fps < 1e-6 || fps > 240.0)
        throw ConfigError("Invalid Allegro sampling settings");
    if (get_int("height") != geometry_.height || get_int("width") != geometry_.width ||
        get_int("num_frames") != geometry_.frames)
        throw ConfigError("Allegro video geometry is fixed by the bundle");

    const auto shape = latent_shape(geometry_);
    const auto count = static_cast<std::size_t>(shape[1] * shape[2] * shape[3] * shape[4]);
    const auto schedule = euler_schedule(static_cast<int>(steps));
    TorchCpuGenerator generator(static_cast<std::uint32_t>(seed));
    std::vector<float> latents(count), noise(count), scaled(count);
    if (request.initial_latents.empty()) {
        generator.normal(latents.data(), latents.size());
    } else {
        if (request.initial_latents.size() != count)
            throw std::invalid_argument(
                "Allegro initial latents must match the bundle's CTHW shape");
        std::copy(request.initial_latents.data(), request.initial_latents.data() + count,
                  latents.begin());
    }
    for (auto& value : latents) {
        value = round_to_bf16(round_to_bf16(value) * schedule.front().sigma);
        if (!std::isfinite(value))
            throw std::invalid_argument("Allegro initial latents must remain finite after scaling");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto start = std::chrono::steady_clock::now();
    Conditioning positive, negative;
    const bool cfg = guidance > 1.0;
    {
        auto encoder = loader_(kEncoder);
        positive = condition(*encoder, request.prompt);
        if (cfg) {
            const auto prompt =
                *internal::config_get<std::string_view>(config, fields, "negative_prompt");
            negative = condition(*encoder, prompt);
        }
    }
    {
        auto transformer = loader_(kTransformer);
        for (const auto& step : schedule) {
            const float divisor = std::hypot(1.0F, step.sigma);
            auto time = timestep_embedding(step.timestep);
            std::transform(latents.begin(), latents.end(), scaled.begin(),
                           [divisor](float x) { return x / divisor; });
            const auto predict = [&](Conditioning& prompt) {
                const TensorMap inputs{
                    {"hidden_states", Tensor{scaled.data(), shape, DType::kFloat32}},
                    {"encoder_hidden_states",
                     Tensor{prompt.embedding.data(), kTextShape, DType::kFloat32}},
                    {"caption_bias",
                     Tensor{prompt.encoder_bias.data(), kBiasShape, DType::kFloat32}},
                    {"timestep_embedding", Tensor{time.data(), kTimeShape, DType::kFloat32}},
                };
                return output(transformer->forward(inputs), "noise_pred", count);
            };
            const auto conditional = predict(positive);
            const auto unconditional = cfg ? predict(negative) : std::vector<float>{};
            generator.normal(noise.data(), noise.size());
            for (std::size_t i = 0; i < count; ++i) {
                const auto eps =
                    cfg ? static_cast<float>(
                              unconditional[i] +
                              guidance * (static_cast<double>(conditional[i]) - unconditional[i]))
                        : conditional[i];
                latents[i] =
                    round_to_bf16(euler_update(latents[i], eps, round_to_bf16(noise[i]), step));
                if (!std::isfinite(latents[i]))
                    throw std::runtime_error("Allegro Euler step produced non-finite latents");
            }
        }
    }
    internal::VideoResult result;
    result.frames = decode(latents);
    for (int i = 0; i < geometry_.frames; ++i)
        result.timestamps_seconds.push_back(i / fps);
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace trtmc::allegro
