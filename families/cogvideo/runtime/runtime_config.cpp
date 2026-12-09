/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogvideo/runtime/runtime_config.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::cogvideo {
namespace {

using nlohmann::json;

void require(bool condition, const std::string& message) {
    if (!condition)
        throw std::invalid_argument("CogVideoX runtime.json: " + message);
}

json parse_json_no_duplicates(std::string_view text) {
    std::vector<std::unordered_set<std::string>> key_stack;
    const json::parser_callback_t cb = [&](int /*depth*/, json::parse_event_t event,
                                           json& parsed) -> bool {
        if (event == json::parse_event_t::object_start) {
            key_stack.emplace_back();
        } else if (event == json::parse_event_t::object_end) {
            if (!key_stack.empty())
                key_stack.pop_back();
        } else if (event == json::parse_event_t::key) {
            if (!key_stack.empty() && !key_stack.back().insert(parsed.get<std::string>()).second)
                throw std::invalid_argument("CogVideoX runtime.json: duplicate JSON key: " +
                                            parsed.get<std::string>());
        }
        return true;
    };
    return json::parse(text.begin(), text.end(), cb);
}

std::int64_t require_int(const json& obj, const char* key, std::int64_t minimum,
                         std::int64_t maximum) {
    require(obj.contains(key), std::string("missing key ") + key);
    const auto& value = obj.at(key);
    require(value.is_number_integer() || value.is_number_unsigned(),
            std::string(key) + " must be an integer");
    if (value.is_number_unsigned()) {
        const auto uval = value.get<std::uint64_t>();
        require(uval <= static_cast<std::uint64_t>(maximum), std::string(key) + " exceeds maximum");
        const auto sval = static_cast<std::int64_t>(uval);
        require(sval >= minimum, std::string(key) + " is below minimum");
        return sval;
    }
    const auto sval = value.get<std::int64_t>();
    require(sval >= minimum && sval <= maximum, std::string(key) + " is out of range");
    return sval;
}

double require_double(const json& obj, const char* key, double minimum, double maximum,
                      bool strict_min = false) {
    require(obj.contains(key), std::string("missing key ") + key);
    const auto& value = obj.at(key);
    require(value.is_number(), std::string(key) + " must be a finite number");
    const double result = value.get<double>();
    require(std::isfinite(result), std::string(key) + " must be finite");
    require(strict_min ? (result > minimum) : (result >= minimum),
            std::string(key) + " is below minimum");
    require(result <= maximum, std::string(key) + " exceeds maximum");
    return result;
}

std::string require_string(const json& obj, const char* key) {
    require(obj.contains(key) && obj.at(key).is_string(), std::string(key) + " must be a string");
    return obj.at(key).get<std::string>();
}

} // namespace

std::size_t RuntimeConfig::latent_numel() const {
    const auto frames = static_cast<std::size_t>(latent_frames);
    const auto channels = static_cast<std::size_t>(latent_channels);
    const auto h = static_cast<std::size_t>(latent_height);
    const auto w = static_cast<std::size_t>(latent_width);
    return frames * channels * h * w;
}

RuntimeConfig parse_runtime_config(std::string_view json_text) {
    const auto root = parse_json_no_duplicates(json_text);
    require(root.is_object(), "root must be a JSON object");

    RuntimeConfig config;
    const auto prec = require_string(root, "precision");
    if (prec == "fp16")
        config.precision = Precision::kFp16;
    else if (prec == "bf16")
        config.precision = Precision::kBf16;
    else if (prec == "fp32")
        config.precision = Precision::kFp32;
    else
        require(false, "unsupported precision: " + prec);

    constexpr std::int64_t kMaxI32 = std::numeric_limits<std::int32_t>::max();
    config.height = static_cast<std::int32_t>(require_int(root, "height", 16, 2048));
    config.width = static_cast<std::int32_t>(require_int(root, "width", 16, 2048));
    config.num_frames = static_cast<std::int32_t>(require_int(root, "num_frames", 1, 129));
    config.text_length = static_cast<std::int32_t>(require_int(root, "text_length", 1, 4096));
    config.text_vocab_size =
        static_cast<std::int32_t>(require_int(root, "text_vocab_size", 3, 1000000));
    config.text_embed_dim =
        static_cast<std::int32_t>(require_int(root, "text_embed_dim", 1, 65536));
    config.inner_dim = static_cast<std::int32_t>(require_int(root, "inner_dim", 16, 65536));
    config.latent_channels =
        static_cast<std::int32_t>(require_int(root, "latent_channels", 1, 1024));
    config.latent_frames = static_cast<std::int32_t>(require_int(root, "latent_frames", 1, 129));
    config.latent_height = static_cast<std::int32_t>(require_int(root, "latent_height", 2, 1024));
    config.latent_width = static_cast<std::int32_t>(require_int(root, "latent_width", 2, 1024));
    config.vae_scale_factor_spatial =
        static_cast<std::int32_t>(require_int(root, "vae_scale_factor_spatial", 1, 64));
    config.vae_scale_factor_temporal =
        static_cast<std::int32_t>(require_int(root, "vae_scale_factor_temporal", 1, 32));
    config.vae_scaling_factor = require_double(root, "vae_scaling_factor", 0.0, 1e6, true);
    const float inv_vae_scale = static_cast<float>(1.0 / config.vae_scaling_factor);
    require(std::isfinite(inv_vae_scale) && inv_vae_scale > 0.0F,
            "1 / vae_scaling_factor must be finite and positive in float32");
    config.vae_init_latent_frames =
        static_cast<std::int32_t>(require_int(root, "vae_init_latent_frames", 1, 3));
    config.vae_init_output_frames =
        static_cast<std::int32_t>(require_int(root, "vae_init_output_frames", 1, 129));
    config.vae_step_chunk_count =
        static_cast<std::int32_t>(require_int(root, "vae_step_chunk_count", 0, 128));
    config.vae_step_output_frames =
        static_cast<std::int32_t>(require_int(root, "vae_step_output_frames", 0, 128));
    config.num_train_timesteps =
        static_cast<std::int32_t>(require_int(root, "num_train_timesteps", 2, 10000));
    config.beta_start = require_double(root, "beta_start", 0.0, 1.0, true);
    config.beta_end = require_double(root, "beta_end", 0.0, 1.0, true);
    config.snr_shift_scale = require_double(root, "snr_shift_scale", 0.0, 1e6, true);
    config.default_num_inference_steps =
        require_int(root, "default_num_inference_steps", 1, config.num_train_timesteps);
    config.default_guidance_scale = require_double(root, "default_guidance_scale", 0.0, 100.0);
    config.default_fps = require_double(root, "default_fps", 1e-6, 240.0, false);

    require(config.beta_start < config.beta_end && config.beta_end < 1.0,
            "expected 0 < beta_start < beta_end < 1");
    require(config.inner_dim % 2 == 0, "inner_dim must be even");
    require(config.height == config.latent_height * config.vae_scale_factor_spatial &&
                config.width == config.latent_width * config.vae_scale_factor_spatial,
            "spatial dimensions disagree with latent dimensions and spatial scale factor");
    require(config.latent_frames == (config.num_frames - 1) / config.vae_scale_factor_temporal + 1,
            "latent_frames disagrees with num_frames and temporal scale factor");
    require(config.latent_numel() >= 16,
            "latent tensor must have at least 16 elements for Torch-compatible RNG");
    require(config.vae_init_latent_frames + 2 * config.vae_step_chunk_count == config.latent_frames,
            "VAE latent chunk plan does not sum to latent_frames");
    require(config.vae_init_output_frames +
                    config.vae_step_chunk_count * config.vae_step_output_frames ==
                config.num_frames,
            "VAE decoded chunk frames do not sum to num_frames");
    if (config.vae_step_chunk_count > 0)
        require(config.vae_step_output_frames >= 1,
                "vae_step_output_frames must be positive when vae_step_chunk_count > 0");
    else
        require(config.vae_step_output_frames == 0,
                "vae_step_output_frames must be 0 when vae_step_chunk_count == 0");

    require(root.contains("vae_cache_specs") && root.at("vae_cache_specs").is_array(),
            "vae_cache_specs must be an array");
    const auto& specs = root.at("vae_cache_specs");
    require(!specs.empty() && specs.size() <= 256, "vae_cache_specs count out of range");
    std::unordered_set<std::string> seen_names;
    config.vae_cache_specs.reserve(specs.size());
    for (const auto& item : specs) {
        require(item.is_object(), "vae_cache_specs entry must be an object");
        VaeCacheSpec spec;
        spec.name = require_string(item, "name");
        require(!spec.name.empty() && seen_names.insert(spec.name).second,
                "duplicate or empty vae_cache_specs name: " + spec.name);
        require(item.contains("shape") && item.at("shape").is_array() &&
                    item.at("shape").size() == 5,
                "vae_cache_specs shape must be rank-5 [1, C, 2, H, W]");
        spec.shape.reserve(5);
        for (const auto& dim : item.at("shape")) {
            require(dim.is_number_integer() || dim.is_number_unsigned(),
                    "vae_cache_specs shape dimension must be an integer");
            std::int64_t val = 0;
            if (dim.is_number_unsigned()) {
                const auto u = dim.get<std::uint64_t>();
                require(u >= 1 && u <= static_cast<std::uint64_t>(kMaxI32),
                        "vae_cache_specs shape dimension out of range");
                val = static_cast<std::int64_t>(u);
            } else {
                val = dim.get<std::int64_t>();
                require(val >= 1 && val <= kMaxI32, "vae_cache_specs shape dimension out of range");
            }
            spec.shape.push_back(val);
        }
        require(spec.shape[0] == 1 && spec.shape[2] == 2,
                "vae_cache_specs shape must have batch=1 and cache_frames=2");
        config.vae_cache_specs.push_back(std::move(spec));
    }

    return config;
}

} // namespace trtmc::cogvideo
