/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_image/runtime/json_config.h"
#include "families/hunyuan_image/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::hunyuan_image {
namespace {

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* metadata = bundle.find_section(name);
    if (!metadata || metadata->length == 0)
        throw std::invalid_argument(std::string("HunyuanImage missing section ") + name);
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name) {
    const auto bytes = section(context.reader, name);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("HunyuanImage could not load ") + name);
    return module;
}

GuidanceConfig read_guidance(const nlohmann::json& values) {
    GuidanceConfig config{
        finite_float(values.at("scale"), "scale"),
        finite_float(values.at("projected_scale"), "projected_scale"),
        finite_float(values.at("momentum"), "momentum"),
        finite_float(values.at("norm_threshold"), "norm_threshold"),
        finite_float(values.at("eta"), "eta"),
        nonnegative_integer<int>(values.at("projected_start_step"), "projected_start_step")};
    if (!std::isfinite(config.scale) || config.scale < 0 ||
        !std::isfinite(config.projected_scale) || config.projected_scale < 0 ||
        !std::isfinite(config.momentum) || std::abs(config.momentum) > 1.0F ||
        !std::isfinite(config.norm_threshold) || config.norm_threshold < 0 ||
        !std::isfinite(config.eta) || config.projected_start_step < 0)
        throw std::invalid_argument("Invalid HunyuanImage guidance configuration");
    return config;
}

RuntimeConfig read_runtime(const nlohmann::json& values) {
    const auto& scheduler = values.at("scheduler");
    RuntimeConfig config{nonnegative_integer(values.at("height"), "height"),
                         nonnegative_integer(values.at("width"), "width"),
                         nonnegative_integer(values.at("factor"), "factor"),
                         nonnegative_integer(values.at("latent_channels"), "latent_channels"),
                         nonnegative_integer(values.at("text_tokens"), "text_tokens"),
                         nonnegative_integer(values.at("text_width"), "text_width"),
                         nonnegative_integer(values.at("glyph_width"), "glyph_width"),
                         finite_float(scheduler.at("shift"), "shift"),
                         static_cast<float>(nonnegative_integer<int>(
                             scheduler.at("train_timesteps"), "train_timesteps")),
                         read_guidance(values.at("guider")),
                         read_guidance(values.at("ocr_guider"))};
    if (config.factor != 32 || config.height < 64 || config.height > 4096 || config.width < 64 ||
        config.width > 4096 || config.height % 64 != 0 || config.width % 64 != 0 ||
        config.height * config.width > 4096 * 32 * 32 || config.latent_channels != 64 ||
        config.text_tokens < 2 || config.text_tokens > 1000 || config.text_width != 3584 ||
        config.glyph_width != 1472 || !std::isfinite(config.scheduler_shift) ||
        config.scheduler_shift <= 0 || !std::isfinite(config.train_timesteps) ||
        config.train_timesteps <= 0)
        throw std::invalid_argument("Invalid HunyuanImage runtime geometry or schedule");
    return config;
}

} // namespace
} // namespace trtmc::hunyuan_image

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::hunyuan_image;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("hunyuan_image does not support --kv-cache-size");
    const auto runtime_data = section(context.reader, "runtime.json");
    const auto values = nlohmann::json::parse(runtime_data.begin(), runtime_data.end());
    auto config = read_runtime(values);
    const auto tokens = section(context.reader, "tokenizer.json");
    Tokenizer tokenizer(nlohmann::json::parse(tokens.begin(), tokens.end()),
                        nonnegative_integer<int>(values.at("text_vocab"), "text_vocab"),
                        nonnegative_integer<int>(values.at("glyph_vocab"), "glyph_vocab"));
    Engines engines{load_engine(context, "text.plan"), load_engine(context, "glyph.plan"),
                    load_engine(context, "denoiser.plan"), load_engine(context, "vae.plan")};
    return new Pipeline(std::move(engines), config, std::move(tokenizer));
}
