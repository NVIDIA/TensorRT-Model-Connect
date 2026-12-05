/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cosmos3/runtime/runtime_config.h"

#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace trtmc::cosmos3 {
namespace {

template <typename T>
T require_value(const nlohmann::json& document, const char* name) {
    if (!document.contains(name))
        throw std::runtime_error(std::string("Cosmos3 runtime.json missing '") + name + "'");
    try {
        return document.at(name).get<T>();
    } catch (const nlohmann::json::exception&) {
        throw std::runtime_error(std::string("Cosmos3 runtime.json has invalid '") + name + "'");
    }
}

void validate_fixed_profile(const RuntimeConfig& config) {
    if (config.negative_prompt.empty())
        throw std::runtime_error("Cosmos3 runtime.json requires a non-empty negative_prompt");
    if (config.num_inference_steps != kInferenceSteps || config.guidance_scale != kGuidanceScale ||
        config.flow_shift != kFlowShift || config.video_height != kVideoHeight ||
        config.video_width != kVideoWidth || config.video_num_frames != kVideoFrames ||
        config.frame_rate != kFrameRate || config.text_seq_len != kTextSequenceLength) {
        throw std::runtime_error(
            "Cosmos3 runtime.json must use the qualified 1280x720, 189-frame, 24 FPS, "
            "35-step, guidance 6, flow-shift 10, 4096-token profile");
    }
    if (config.seed < 0)
        throw std::runtime_error("Cosmos3 runtime.json seed must be non-negative");
    if (config.context_parallel_size != 1 && config.context_parallel_size != 2)
        throw std::runtime_error("Cosmos3 context_parallel_size must be 1 or 2");
}

std::int32_t checked_i32(std::int64_t value, std::int32_t min_value, const char* name) {
    if (value < min_value || value > std::numeric_limits<std::int32_t>::max()) {
        throw internal::ConfigError(std::string("Cosmos3 ") + name + " out of range");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view text) {
    nlohmann::json document;
    try {
        document = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("Cosmos3 runtime.json is invalid JSON: " +
                                 std::string(error.what()));
    }
    if (!document.is_object())
        throw std::runtime_error("Cosmos3 runtime.json must be an object");
    constexpr std::array<const char*, 11> fields = {
        "negative_prompt",
        "num_inference_steps",
        "guidance_scale",
        "flow_shift",
        "seed",
        "video_height",
        "video_width",
        "video_num_frames",
        "frame_rate",
        "text_seq_len",
        "context_parallel_size",
    };
    if (document.size() != fields.size())
        throw std::runtime_error("Cosmos3 runtime.json has an unexpected field set");
    for (const char* field : fields) {
        if (!document.contains(field))
            throw std::runtime_error(std::string("Cosmos3 runtime.json missing '") + field + "'");
    }

    RuntimeConfig config{
        require_value<std::string>(document, "negative_prompt"),
        require_value<std::int32_t>(document, "num_inference_steps"),
        require_value<float>(document, "guidance_scale"),
        require_value<float>(document, "flow_shift"),
        require_value<std::int32_t>(document, "seed"),
        require_value<std::int32_t>(document, "video_height"),
        require_value<std::int32_t>(document, "video_width"),
        require_value<std::int32_t>(document, "video_num_frames"),
        require_value<std::int32_t>(document, "frame_rate"),
        require_value<std::int32_t>(document, "text_seq_len"),
        require_value<std::int32_t>(document, "context_parallel_size"),
    };
    validate_fixed_profile(config);
    return config;
}

std::vector<internal::ConfigField> config_fields(const RuntimeConfig& runtime) {
    return {
        {"negative_prompt", internal::ConfigKind::String,
         internal::ConfigValue{runtime.negative_prompt}, "Negative prompt for guidance"},
        {"num_steps", internal::ConfigKind::I64,
         internal::ConfigValue{static_cast<std::int64_t>(runtime.num_inference_steps)},
         "Denoising steps (must match runtime.json)"},
        {"guidance_scale", internal::ConfigKind::F64,
         internal::ConfigValue{static_cast<double>(runtime.guidance_scale)},
         "Classifier-free guidance scale (must match runtime.json)"},
        {"flow_shift", internal::ConfigKind::F64,
         internal::ConfigValue{static_cast<double>(runtime.flow_shift)},
         "Flow-matching schedule shift (must match runtime.json)"},
        {"seed", internal::ConfigKind::I64,
         internal::ConfigValue{static_cast<std::int64_t>(runtime.seed)}, "PRNG seed"},
        {"height", internal::ConfigKind::I64,
         internal::ConfigValue{static_cast<std::int64_t>(runtime.video_height)},
         "Video height in pixels (must match runtime.json)"},
        {"width", internal::ConfigKind::I64,
         internal::ConfigValue{static_cast<std::int64_t>(runtime.video_width)},
         "Video width in pixels (must match runtime.json)"},
    };
}

GenerationRequest resolve_request(const RuntimeConfig& runtime, internal::ConfigView config,
                                  Span<const internal::ConfigField> fields) {
    validate_fixed_profile(runtime);
    internal::validate_config(fields, config);

    const auto steps = checked_i32(internal::config_get<std::int64_t>(config, fields, "num_steps")
                                       .value_or(runtime.num_inference_steps),
                                   1, "num_steps");
    if (steps != runtime.num_inference_steps)
        throw internal::ConfigError("Cosmos3 num_steps must match runtime.json");

    const double guidance = internal::config_get<double>(config, fields, "guidance_scale")
                                .value_or(static_cast<double>(runtime.guidance_scale));
    if (!std::isfinite(guidance) || static_cast<float>(guidance) != runtime.guidance_scale)
        throw internal::ConfigError("Cosmos3 guidance_scale must match runtime.json");

    const double shift = internal::config_get<double>(config, fields, "flow_shift")
                             .value_or(static_cast<double>(runtime.flow_shift));
    if (!std::isfinite(shift) || static_cast<float>(shift) != runtime.flow_shift)
        throw internal::ConfigError("Cosmos3 flow_shift must match runtime.json");

    const auto height = checked_i32(
        internal::config_get<std::int64_t>(config, fields, "height").value_or(runtime.video_height),
        1, "height");
    if (height != runtime.video_height)
        throw internal::ConfigError("Cosmos3 height must match runtime.json");

    const auto width = checked_i32(
        internal::config_get<std::int64_t>(config, fields, "width").value_or(runtime.video_width),
        1, "width");
    if (width != runtime.video_width)
        throw internal::ConfigError("Cosmos3 width must match runtime.json");

    const auto seed = checked_i32(
        internal::config_get<std::int64_t>(config, fields, "seed").value_or(runtime.seed), 0,
        "seed");

    const auto neg = internal::config_get<std::string_view>(config, fields, "negative_prompt");
    const std::string negative_prompt =
        (neg && !neg->empty()) ? std::string(*neg) : runtime.negative_prompt;
    if (negative_prompt.empty())
        throw internal::ConfigError("Cosmos3 negative prompt must not be empty");

    return {
        negative_prompt, steps, static_cast<float>(guidance), static_cast<float>(shift), seed,
    };
}

} // namespace trtmc::cosmos3
