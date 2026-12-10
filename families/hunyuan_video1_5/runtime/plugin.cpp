/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/json_config.h"
#include "families/hunyuan_video1_5/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::hunyuan_video1_5 {
namespace {

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* metadata = bundle.find_section(name);
    if (!metadata || metadata->length == 0)
        throw std::invalid_argument(std::string("HunyuanVideo 1.5 missing section ") + name);
    return bundle.read_section(name);
}

// TensorRT plan deserialization executes only after core/runtime/loader/family_loader.cpp
// validates the caller-supplied bundle container and dispatches to this family entry point.
std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    const auto bytes = section(context.reader, name);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("HunyuanVideo 1.5 could not load ") + name);
    return module;
}

GuidanceConfig read_guidance(const nlohmann::json& values) {
    if (!values.is_object())
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 guidance object");
    GuidanceConfig config{finite_float(values.at("scale"), "scale")};
    if (!std::isfinite(config.scale) || config.scale < 0.0F)
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 guidance scale");
    return config;
}

} // namespace

RuntimeConfig parse_runtime_config(const nlohmann::json& values) {
    const auto& scheduler = values.at("scheduler");
    if (!scheduler.is_object())
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 scheduler object");
    RuntimeConfig config{
        nonnegative_integer(values.at("height"), "height"),
        nonnegative_integer(values.at("width"), "width"),
        nonnegative_integer(values.at("num_frames"), "num_frames"),
        nonnegative_integer(values.at("spatial_factor"), "spatial_factor"),
        nonnegative_integer(values.at("temporal_factor"), "temporal_factor"),
        nonnegative_integer(values.at("latent_channels"), "latent_channels"),
        nonnegative_integer(values.at("text_tokens"), "text_tokens"),
        nonnegative_integer(values.at("text_width"), "text_width"),
        nonnegative_integer(values.at("glyph_tokens"), "glyph_tokens"),
        nonnegative_integer(values.at("glyph_width"), "glyph_width"),
        finite_float(scheduler.at("shift"), "shift"),
        static_cast<float>(
            nonnegative_integer<int>(scheduler.at("train_timesteps"), "train_timesteps")),
        read_guidance(values.at("guider")),
    };
    const bool valid_spatial = config.spatial_factor == 16 && config.temporal_factor == 4 &&
                               config.height >= 16 && config.height <= 4096 && config.width >= 16 &&
                               config.width <= 4096 && config.height % 16 == 0 &&
                               config.width % 16 == 0;
    if (!valid_spatial)
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 runtime video geometry");
    const bool valid_frames = config.num_frames >= 1 && config.num_frames <= 257 &&
                              (config.num_frames - 1) % config.temporal_factor == 0;
    if (!valid_frames)
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 runtime video frame count");
    const std::int64_t latent_frames = (config.num_frames - 1) / config.temporal_factor + 1;
    const std::int64_t latent_hw =
        (config.height / config.spatial_factor) * (config.width / config.spatial_factor);
    const std::int64_t latent_tokens = latent_frames * latent_hw;
    if (latent_hw > 4096 || latent_tokens > 65536 || config.latent_channels != 32 ||
        config.text_tokens < 2 || config.text_tokens > 1000 || config.text_width != 3584 ||
        config.glyph_tokens != kGlyphTokens || config.glyph_width != 1472 ||
        !std::isfinite(config.scheduler_shift) || config.scheduler_shift <= 0.0F ||
        !std::isfinite(config.train_timesteps) || config.train_timesteps <= 0.0F)
        throw std::invalid_argument("Invalid HunyuanVideo 1.5 runtime parameters");
    (void)flow_match_sigmas(1000, config.scheduler_shift);
    return config;
}

} // namespace trtmc::hunyuan_video1_5

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::hunyuan_video1_5;
    if (context.reader.info().task != trtmc::internal::ITextToVideo::kTask)
        throw std::invalid_argument("hunyuan_video1_5 only supports text_to_video bundles");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("hunyuan_video1_5 does not support --kv-cache-size");
    const auto runtime_data = section(context.reader, "runtime.json");
    const auto values = parse_json_bytes(runtime_data, "runtime.json");
    const auto config = parse_runtime_config(values);
    const auto token_data = section(context.reader, "tokenizer.json");
    Tokenizer tokenizer(parse_json_bytes(token_data, "tokenizer.json"),
                        nonnegative_integer<int>(values.at("text_vocab"), "text_vocab"),
                        nonnegative_integer<int>(values.at("glyph_vocab"), "glyph_vocab"));
    Engines engines{load_engine(context, "text.plan"), load_engine(context, "glyph.plan"),
                    load_engine(context, "denoiser.plan"), load_engine(context, "vae.plan")};
    return new Pipeline(std::move(engines), config, std::move(tokenizer));
}
