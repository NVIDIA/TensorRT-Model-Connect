/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::ltx2 {
namespace {

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("LTX-2 missing bundle section: ") + name);
    return bundle.read_section(name);
}

std::int32_t positive_int(const nlohmann::json& json, const char* name) {
    const auto& entry = json.at(name);
    if (!entry.is_number_integer())
        throw std::runtime_error(std::string("LTX-2 requires integer runtime field: ") + name);
    const auto value = entry.get<std::int64_t>();
    if (value <= 0 || value > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error(std::string("LTX-2 invalid runtime field: ") + name);
    return static_cast<std::int32_t>(value);
}

RuntimeConfig parse(const std::vector<char>& bytes) {
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    RuntimeConfig config{};
    config.width = positive_int(json, "width");
    config.height = positive_int(json, "height");
    config.frames = positive_int(json, "num_frames");
    config.text_length = positive_int(json, "text_length");
    config.video_tokens = positive_int(json, "video_tokens");
    config.audio_tokens = positive_int(json, "audio_tokens");
    config.sample_rate = positive_int(json, "sample_rate");
    config.fps = json.at("fps").get<double>();
    config.guidance_scale = json.at("guidance_scale").get<float>();
    config.sigmas = json.at("sigmas").get<std::vector<float>>();
    config.timesteps = json.at("timesteps").get<std::vector<float>>();
    if (positive_int(json, "conditioning_batch_size") != 2)
        throw std::runtime_error("LTX-2 requires paired negative/positive conditioning");
    if (config.width % 32 || config.height % 32 || (config.frames - 1) % 8 ||
        config.text_length > 1024 || config.sample_rate != 24000 || !std::isfinite(config.fps) ||
        config.fps <= 0 || !std::isfinite(config.guidance_scale) || config.guidance_scale < 0 ||
        config.timesteps.size() != 40 || config.sigmas.size() != 41 || config.sigmas.back() != 0.0F)
        throw std::runtime_error("LTX-2 runtime geometry or diffusion schedule is invalid");
    const auto expected_tokens = (static_cast<std::int64_t>(config.frames - 1) / 8 + 1) *
                                 (config.height / 32) * (config.width / 32);
    if (config.video_tokens != expected_tokens)
        throw std::runtime_error("LTX-2 video token count does not match latent geometry");
    for (std::size_t i = 0; i < config.sigmas.size(); ++i) {
        if (!std::isfinite(config.sigmas[i]) || config.sigmas[i] < 0 ||
            (i && config.sigmas[i] > config.sigmas[i - 1]))
            throw std::runtime_error("LTX-2 requires a finite decreasing sigma schedule");
    }
    for (const auto value : config.timesteps)
        if (!std::isfinite(value) || value < 0)
            throw std::runtime_error("LTX-2 requires finite nonnegative timesteps");
    return config;
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    const auto plan = section(context.reader, name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("LTX-2 cannot load engine: ") + name);
    module->set_timing_label(name);
    return module;
}

} // namespace
} // namespace trtmc::ltx2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::ltx2;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ltx2 does not support --kv-cache-size");
    if (context.reader.info().family != "ltx2" ||
        context.reader.info().task != "text_to_audio_video")
        throw std::invalid_argument("LTX-2 requires its text_to_audio_video bundle");
    auto config = parse(section(context.reader, "runtime.json"));
    const auto tokenizer = section(context.reader, "tokenizer.json");
    Modules modules{load(context, "text.plan"), load(context, "connectors.plan"),
                    load(context, "joint.plan"), load(context, "video_decode.plan"),
                    load(context, "audio_decode.plan")};
    return new Pipeline(std::move(modules), std::move(config),
                        Tokenizer(std::string(tokenizer.begin(), tokenizer.end())));
}
