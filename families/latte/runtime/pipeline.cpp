/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/latte/runtime/pipeline.h"

#include "families/latte/runtime/torch_random.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unicode/locid.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <utility>

namespace trtmc::latte {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using internal::ConfigValue;

constexpr std::int64_t kChannels = 4;
constexpr std::int64_t kFrames = 16;
constexpr std::int64_t kSide = 512;
constexpr std::int64_t kLatentSide = 64;
constexpr std::int64_t kLength = 120;
constexpr std::int64_t kWidth = 4096;
constexpr std::size_t kLatentPlane = kLatentSide * kLatentSide;
constexpr std::size_t kImagePlane = kSide * kSide;
constexpr std::size_t kLatentElements = kChannels * kFrames * kLatentPlane;
constexpr float kMasked = -1e30F;
constexpr auto kTextPlan = "text_encoder.plan";
constexpr auto kTransformerPlan = "transformer.plan";
constexpr auto kDecoderPlan = "vae_decoder.plan";

const std::vector<std::int64_t> kLatentShape{1, kChannels, kFrames, kLatentSide, kLatentSide};
const std::vector<std::int64_t> kIdsShape{1, kLength};
const std::vector<std::int64_t> kTextShape{1, kLength, kWidth};
const std::vector<std::int64_t> kBiasShape{1, 1, 1, kLength};
const std::vector<std::int64_t> kFrameShape{1, 3, kSide, kSide};
const std::vector<std::int64_t> kFrameLatentShape{1, kChannels, kLatentSide, kLatentSide};

constexpr std::array kFields{
    ConfigField{"negative_prompt", ConfigKind::String, ConfigValue{std::string_view{}},
                "Negative caption for classifier-free guidance"},
    ConfigField{"num_steps", ConfigKind::I64, ConfigValue{std::int64_t{50}}, "DDIM steps"},
    ConfigField{"guidance_scale", ConfigKind::F64, ConfigValue{7.5},
                "Classifier-free guidance scale"},
    ConfigField{"seed", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Initial noise seed"},
    ConfigField{"height", ConfigKind::I64, ConfigValue{kSide}, "Video height, fixed at 512"},
    ConfigField{"width", ConfigKind::I64, ConfigValue{kSide}, "Video width, fixed at 512"},
    ConfigField{"num_frames", ConfigKind::I64, ConfigValue{kFrames},
                "Video frame count, fixed at 16"},
    ConfigField{"fps", ConfigKind::F64, ConfigValue{8.0}, "Presentation frame rate"},
};

void require_port(const ITrtModule& module, const char* name,
                  const std::vector<std::int64_t>& shape, bool input,
                  DType dtype = DType::kFloat32) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
        throw std::invalid_argument(std::string("Latte engine contract mismatch: ") + name);
}

std::vector<float> read_output(const TensorMap& output, const char* name,
                               const std::vector<std::int64_t>& shape) {
    const auto found = output.find(name);
    if (found == output.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || found->second.data == nullptr)
        throw std::runtime_error(std::string("Latte invalid output: ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    const auto count = found->second.numel();
    if (std::any_of(data, data + count, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error(std::string("Latte non-finite output: ") + name);
    return {data, data + count};
}

std::string normalize_caption(std::string_view input) {
    if (input.size() > 65536)
        throw std::invalid_argument("Latte caption exceeds 65536 bytes");
    const auto* bytes = reinterpret_cast<const uint8_t*>(input.data());
    const auto size = static_cast<int32_t>(input.size());
    int32_t first = size;
    int32_t end = size;
    for (int32_t offset = 0; offset < size;) {
        const int32_t start = offset;
        UChar32 cp;
        U8_NEXT(bytes, offset, size, cp);
        if (cp < 0)
            throw std::invalid_argument("Latte caption is not valid UTF-8");
        if (!u_isUWhiteSpace(cp) && !(cp >= 0x1c && cp <= 0x1f)) {
            first = std::min(first, start);
            end = offset;
        }
    }
    if (first == size)
        return {};
    auto text = icu::UnicodeString::fromUTF8(input.substr(first, end - first));
    std::string result;
    text.toLower(icu::Locale::getRoot()).toUTF8String(result);
    return result;
}

struct Prompt {
    std::vector<float> embedding;
    std::size_t length;
};

Prompt encode(ITrtModule& encoder, const T5Tokenizer& tokenizer, std::string_view caption) {
    const auto text = normalize_caption(caption);
    std::size_t length = 0;
    auto ids = tokenizer.encode_padded(text, kLength, length);
    std::array<float, kLength> mask{};
    std::fill(mask.begin() + length, mask.end(), kMasked);
    const TensorMap inputs{
        {"input_ids", Tensor{ids.data(), kIdsShape, DType::kInt32}},
        {"attention_bias", Tensor{mask.data(), kBiasShape, DType::kFloat32}},
    };
    return {read_output(encoder.forward(inputs), "text_embeddings", kTextShape), length};
}

} // namespace

LattePipeline::LattePipeline(ModuleLoader loader, T5Tokenizer tokenizer)
    : loader_(std::move(loader)), tokenizer_(std::move(tokenizer)) {
    {
        auto encoder = loader_(kTextPlan);
        require_port(*encoder, "input_ids", kIdsShape, true, DType::kInt32);
        require_port(*encoder, "attention_bias", kBiasShape, true);
        require_port(*encoder, "text_embeddings", kTextShape, false);
    }
    {
        auto transformer = loader_(kTransformerPlan);
        require_port(*transformer, "hidden_states", kLatentShape, true);
        require_port(*transformer, "encoder_hidden_states", kTextShape, true);
        require_port(*transformer, "encoder_attention_bias", kBiasShape, true);
        require_port(*transformer, "timestep_embedding", {1, 256}, true);
        require_port(*transformer, "noise_pred", kLatentShape, false);
    }
    {
        auto decoder = loader_(kDecoderPlan);
        require_port(*decoder, "latents", kFrameLatentShape, true);
        require_port(*decoder, "frames", kFrameShape, false);
    }
}

std::vector<internal::TaskInstance> LattePipeline::task_bindings() {
    return {internal::bind<internal::ITextToVideo>(*this, {kFields.data(), kFields.size()})};
}

internal::VideoResult LattePipeline::run(const internal::TextToVideoRequest& request,
                                         internal::ConfigView config) {
    const Span<const ConfigField> fields{kFields.data(), kFields.size()};
    internal::validate_config(fields, config);
    const auto steps = *internal::config_get<std::int64_t>(config, fields, "num_steps");
    const auto seed = *internal::config_get<std::int64_t>(config, fields, "seed");
    const auto guidance = *internal::config_get<double>(config, fields, "guidance_scale");
    const auto fps = *internal::config_get<double>(config, fields, "fps");
    if (steps < 1 || steps > kTrainingSteps)
        throw internal::ConfigError("Latte num_steps must be in [1, 1000]");
    if (seed < 0 || seed > std::numeric_limits<std::uint32_t>::max())
        throw internal::ConfigError("Latte seed must be in [0, 4294967295]");
    if (!std::isfinite(guidance) || guidance < 0.0 || guidance > 100.0)
        throw internal::ConfigError("Latte guidance_scale must be finite and in [0, 100]");
    if (!std::isfinite(fps) || fps < 1e-6 || fps > 240.0)
        throw internal::ConfigError("Latte fps must be finite and in [1e-6, 240]");
    if (*internal::config_get<std::int64_t>(config, fields, "height") != kSide ||
        *internal::config_get<std::int64_t>(config, fields, "width") != kSide ||
        *internal::config_get<std::int64_t>(config, fields, "num_frames") != kFrames)
        throw internal::ConfigError("Latte geometry is fixed at 512x512 and 16 frames");
    const auto negative_caption =
        *internal::config_get<std::string_view>(config, fields, "negative_prompt");

    std::vector<float> latents(kLatentElements);
    if (request.initial_latents.empty()) {
        TorchCpuGenerator(static_cast<std::uint32_t>(seed)).normal(latents.data(), latents.size());
    } else {
        if (request.initial_latents.size() != latents.size() ||
            std::any_of(request.initial_latents.begin(), request.initial_latents.end(),
                        [](float value) { return !std::isfinite(value); }))
            throw std::invalid_argument(
                "Latte initial_latents must be finite in [1,4,16,64,64] order");
        std::copy(request.initial_latents.begin(), request.initial_latents.end(), latents.begin());
    }

    std::lock_guard lock(mutex_);
    const auto start = std::chrono::steady_clock::now();
    const bool use_cfg = guidance > 1.0;
    Prompt positive{};
    Prompt negative{};
    {
        auto encoder = loader_(kTextPlan);
        positive = encode(*encoder, tokenizer_, request.prompt);
        if (use_cfg)
            negative = encode(*encoder, tokenizer_, negative_caption);
    }
    {
        auto transformer = loader_(kTransformerPlan);
        // Diffusers' mask_feature clips both captions to the positive caption length.
        std::array<float, kLength> mask{};
        std::fill(mask.begin() + positive.length, mask.end(), kMasked);
        for (const auto timestep : DdimScheduler::timesteps(static_cast<int>(steps))) {
            auto time = timestep_embedding(timestep);
            auto predict = [&](Prompt& prompt) {
                const TensorMap inputs{
                    {"hidden_states", Tensor{latents.data(), kLatentShape, DType::kFloat32}},
                    {"encoder_hidden_states",
                     Tensor{prompt.embedding.data(), kTextShape, DType::kFloat32}},
                    {"encoder_attention_bias", Tensor{mask.data(), kBiasShape, DType::kFloat32}},
                    {"timestep_embedding", Tensor{time.data(), {1, 256}, DType::kFloat32}},
                };
                return read_output(transformer->forward(inputs), "noise_pred", kLatentShape);
            };
            auto epsilon = predict(positive);
            if (use_cfg) {
                const auto unconditional = predict(negative);
                for (std::size_t i = 0; i < epsilon.size(); ++i) {
                    const double base = unconditional[i];
                    epsilon[i] = static_cast<float>(base + guidance * (epsilon[i] - base));
                }
            }
            scheduler_.step(timestep, static_cast<int>(steps), {latents.data(), latents.size()},
                            {epsilon.data(), epsilon.size()});
        }
    }

    internal::VideoResult result;
    result.frames.width = kSide;
    result.frames.height = kSide;
    result.frames.channels = 3;
    result.frames.num_frames = kFrames;
    result.frames.pixels.resize(kFrames * kImagePlane * 3);
    result.timestamps_seconds.resize(kFrames);
    auto decoder = loader_(kDecoderPlan);
    std::vector<float> frame_latents(kChannels * kLatentPlane);
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        for (std::size_t channel = 0; channel < kChannels; ++channel) {
            for (std::size_t p = 0; p < kLatentPlane; ++p) {
                const float value =
                    latents[(channel * kFrames + frame) * kLatentPlane + p] * (1.0F / 0.18215F);
                if (!std::isfinite(value))
                    throw std::runtime_error("Latte latent scaling overflow");
                frame_latents[channel * kLatentPlane + p] = value;
            }
        }
        const TensorMap inputs{
            {"latents", Tensor{frame_latents.data(), kFrameLatentShape, DType::kFloat32}}};
        const auto pixels = read_output(decoder->forward(inputs), "frames", kFrameShape);
        for (std::size_t p = 0; p < kImagePlane; ++p)
            for (std::size_t channel = 0; channel < 3; ++channel)
                result.frames.pixels[(frame * kImagePlane + p) * 3 + channel] =
                    std::clamp(pixels[channel * kImagePlane + p] * 0.5F + 0.5F, 0.0F, 1.0F);
        result.timestamps_seconds[frame] = static_cast<double>(frame) / fps;
    }
    result.inference_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace trtmc::latte
