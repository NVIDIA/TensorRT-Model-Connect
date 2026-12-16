/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dit/runtime/config_loader.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::dit {
namespace {

constexpr std::size_t kMaxPromptBytes = 4096U;
constexpr std::int32_t kMaxImageSize = 1024;
constexpr std::int32_t kMaxLatentSize = 128;
constexpr std::int32_t kMaxSpatialScale = 128;
constexpr std::int32_t kMaxLatentChannels = 64;
constexpr std::int32_t kMaxTrainTimesteps = 100000;

nlohmann::json parse_strict_json(const char* data, std::size_t size) {
    if (data == nullptr || size == 0 || size > kMaxRuntimeJsonBytes)
        throw std::invalid_argument("DiT runtime.json must be non-empty and at most 8 MiB");
    if (std::memchr(data, '\0', size) != nullptr)
        throw std::invalid_argument("DiT runtime.json must not contain raw NUL bytes");

    std::vector<std::unordered_set<std::string>> scopes;
    nlohmann::json::parser_callback_t callback =
        [&scopes](int /*depth*/, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
            if (event == nlohmann::json::parse_event_t::object_start) {
                scopes.emplace_back();
            } else if (event == nlohmann::json::parse_event_t::object_end) {
                if (!scopes.empty())
                    scopes.pop_back();
            } else if (event == nlohmann::json::parse_event_t::key) {
                if (scopes.empty() || !scopes.back().insert(parsed.get<std::string>()).second)
                    throw std::invalid_argument("DiT runtime.json contains duplicate object keys");
            }
            return true;
        };

    try {
        return nlohmann::json::parse(data, data + size, callback, /*allow_exceptions=*/true);
    } catch (const nlohmann::json::exception& err) {
        throw std::invalid_argument(std::string("DiT invalid runtime.json: ") + err.what());
    }
}

const nlohmann::json& require_field(const nlohmann::json& obj, const char* name) {
    const auto it = obj.find(name);
    if (it == obj.end() || it->is_null())
        throw std::invalid_argument(std::string("DiT runtime.json missing required field: ") +
                                    name);
    return *it;
}

std::int32_t read_bounded_i32(const nlohmann::json& obj, const char* name, std::int32_t low,
                              std::int32_t high) {
    const auto& val = require_field(obj, name);
    if (!val.is_number_integer())
        throw std::invalid_argument(std::string("DiT field must be an integer: ") + name);
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (low < 0 && u > static_cast<std::uint64_t>(high))
            throw std::invalid_argument(std::string("DiT integer out of range: ") + name);
        if (low >= 0 &&
            (u < static_cast<std::uint64_t>(low) || u > static_cast<std::uint64_t>(high)))
            throw std::invalid_argument(std::string("DiT integer out of range: ") + name);
        return static_cast<std::int32_t>(u);
    }
    const auto s = val.get<std::int64_t>();
    if (s < static_cast<std::int64_t>(low) || s > static_cast<std::int64_t>(high))
        throw std::invalid_argument(std::string("DiT integer out of range: ") + name);
    return static_cast<std::int32_t>(s);
}

bool read_bool(const nlohmann::json& obj, const char* name) {
    const auto& val = require_field(obj, name);
    if (!val.is_boolean())
        throw std::invalid_argument(std::string("DiT field must be a boolean: ") + name);
    return val.get<bool>();
}

double read_finite_double(const nlohmann::json& obj, const char* name, double min_exclusive) {
    const auto& val = require_field(obj, name);
    if (!val.is_number() || val.is_boolean())
        throw std::invalid_argument(std::string("DiT field must be numeric: ") + name);
    const double d = val.get<double>();
    if (!std::isfinite(d) || !(d > min_exclusive))
        throw std::invalid_argument(std::string("DiT numeric field out of range: ") + name);
    return d;
}

std::string read_nonempty_string(const nlohmann::json& obj, const char* name) {
    const auto& val = require_field(obj, name);
    if (!val.is_string())
        throw std::invalid_argument(std::string("DiT field must be a string: ") + name);
    auto s = val.get<std::string>();
    if (s.empty())
        throw std::invalid_argument(std::string("DiT string field must be non-empty: ") + name);
    return s;
}

std::optional<std::int32_t> parse_canonical_class_index(std::string_view text,
                                                        std::int32_t num_classes) noexcept {
    if (text.empty())
        return std::nullopt;
    if (text.size() > 1 && text.front() == '0')
        return std::nullopt;
    std::int64_t accum = 0;
    for (const char ch : text) {
        if (ch < '0' || ch > '9')
            return std::nullopt;
        accum = accum * 10 + (ch - '0');
        if (accum >= num_classes)
            return std::nullopt;
    }
    return static_cast<std::int32_t>(accum);
}

} // namespace

RuntimeMetadata parse_runtime_metadata(const char* data, std::size_t size) {
    const auto root = parse_strict_json(data, size);
    if (!root.is_object())
        throw std::invalid_argument("DiT runtime.json root must be a JSON object");

    RuntimeMetadata meta;
    meta.image_size = read_bounded_i32(root, "image_size", 8, kMaxImageSize);
    meta.latent_size = read_bounded_i32(root, "latent_size", 1, kMaxLatentSize);
    meta.latent_channels = read_bounded_i32(root, "latent_channels", 1, kMaxLatentChannels);
    meta.num_classes = read_bounded_i32(root, "num_classes", kDitNumClasses, kDitNumClasses);
    constexpr double kMinNormalF32 = static_cast<double>(std::numeric_limits<float>::min());
    constexpr double kMaxFiniteF32 = static_cast<double>(std::numeric_limits<float>::max());
    constexpr double kMinSafeVaeScale = 1.0 / kMaxFiniteF32;
    constexpr double kMaxSafeVaeScale = 1.0 / kMinNormalF32;
    meta.vae_scaling_factor = read_finite_double(root, "vae_scaling_factor", 0.0);
    if (meta.vae_scaling_factor <= kMinSafeVaeScale || meta.vae_scaling_factor >= kMaxSafeVaeScale)
        throw std::invalid_argument("DiT vae_scaling_factor has out-of-range FP32 reciprocal");
    const double inv_scale_d = 1.0 / meta.vae_scaling_factor;
    if (!std::isfinite(inv_scale_d) || inv_scale_d < kMinNormalF32 || inv_scale_d > kMaxFiniteF32)
        throw std::invalid_argument("DiT vae_scaling_factor has out-of-range FP32 reciprocal");
    const float inv_scale = static_cast<float>(inv_scale_d);
    if (!std::isfinite(inv_scale) || inv_scale < std::numeric_limits<float>::min())
        throw std::invalid_argument(
            "DiT vae_scaling_factor has non-finite or subnormal FP32 reciprocal");

    if (meta.image_size % meta.latent_size != 0)
        throw std::invalid_argument("DiT image_size must be a multiple of latent_size");
    const std::int32_t spatial_scale = meta.image_size / meta.latent_size;
    if (spatial_scale < 1 || spatial_scale > kMaxSpatialScale ||
        (spatial_scale & (spatial_scale - 1)) != 0)
        throw std::invalid_argument(
            "DiT image_size / latent_size must be a power-of-two VAE scale factor in [1, 128]");

    const auto& labels_json = require_field(root, "label_to_id");
    if (!labels_json.is_object() || labels_json.empty())
        throw std::invalid_argument("DiT label_to_id must be a non-empty JSON object");
    for (auto it = labels_json.begin(); it != labels_json.end(); ++it) {
        if (it.key().empty() || it.key().size() > kMaxPromptBytes ||
            it.key().find('\0') != std::string::npos)
            throw std::invalid_argument("DiT label_to_id contains an invalid label key");
        const auto& val = it.value();
        if (!val.is_number_integer())
            throw std::invalid_argument("DiT label_to_id values must be integers");
        std::int64_t cid = -1;
        if (val.is_number_unsigned()) {
            const auto u = val.get<std::uint64_t>();
            if (u >= static_cast<std::uint64_t>(meta.num_classes))
                throw std::invalid_argument("DiT label_to_id class index out of range");
            cid = static_cast<std::int64_t>(u);
        } else {
            cid = val.get<std::int64_t>();
            if (cid < 0 || cid >= meta.num_classes)
                throw std::invalid_argument("DiT label_to_id class index out of range");
        }
        if (const auto numeric_alias = parse_canonical_class_index(it.key(), meta.num_classes)) {
            if (*numeric_alias != static_cast<std::int32_t>(cid))
                throw std::invalid_argument(
                    "DiT label_to_id numeric alias conflicts with canonical class index");
        }
        meta.label_to_id.emplace(it.key(), static_cast<std::int32_t>(cid));
    }

    const auto& sched_json = require_field(root, "scheduler");
    if (!sched_json.is_object())
        throw std::invalid_argument("DiT scheduler metadata must be a JSON object");

    auto& sched = meta.scheduler;
    sched.num_train_timesteps =
        read_bounded_i32(sched_json, "num_train_timesteps", 1, kMaxTrainTimesteps);
    sched.clip_sample = read_bool(sched_json, "clip_sample");
    sched.clip_sample_range = read_finite_double(sched_json, "clip_sample_range", 0.0);
    if (sched.clip_sample_range < kMinNormalF32 || sched.clip_sample_range > kMaxFiniteF32)
        throw std::invalid_argument("DiT clip_sample_range outside normal float32 range");
    sched.set_alpha_to_one = read_bool(sched_json, "set_alpha_to_one");
    sched.steps_offset =
        read_bounded_i32(sched_json, "steps_offset", 0, sched.num_train_timesteps - 1);

    const auto pred_str = read_nonempty_string(sched_json, "prediction_type");
    if (pred_str == "epsilon")
        sched.prediction_type = PredictionType::Epsilon;
    else if (pred_str == "sample")
        sched.prediction_type = PredictionType::Sample;
    else if (pred_str == "v_prediction")
        sched.prediction_type = PredictionType::VPrediction;
    else
        throw std::invalid_argument("DiT unsupported prediction_type: " + pred_str);

    const auto spacing_str = read_nonempty_string(sched_json, "timestep_spacing");
    if (spacing_str == "leading")
        sched.timestep_spacing = TimestepSpacing::Leading;
    else
        throw std::invalid_argument("DiT requires DDIM timestep_spacing='leading', got: " +
                                    spacing_str);

    const auto& alphas_json = require_field(sched_json, "alphas_cumprod");
    if (!alphas_json.is_array() ||
        alphas_json.size() != static_cast<std::size_t>(sched.num_train_timesteps))
        throw std::invalid_argument("DiT alphas_cumprod length must equal num_train_timesteps");
    sched.alphas_cumprod.reserve(alphas_json.size());
    for (const auto& item : alphas_json) {
        if (!item.is_number() || item.is_boolean())
            throw std::invalid_argument("DiT alphas_cumprod entries must be numbers");
        const double a = item.get<double>();
        if (!std::isfinite(a) || a < kMinNormalF32 || a >= 1.0)
            throw std::invalid_argument(
                "DiT alphas_cumprod entry must lie in [float32_min_normal, 1)");
        if (!sched.alphas_cumprod.empty() && a > sched.alphas_cumprod.back())
            throw std::invalid_argument("DiT alphas_cumprod must be non-increasing");
        sched.alphas_cumprod.push_back(a);
    }
    return meta;
}

std::int32_t resolve_class_id(const RuntimeMetadata& meta, std::string_view prompt,
                              std::optional<std::int64_t> explicit_class_id) {
    if (prompt.size() > kMaxPromptBytes)
        throw std::invalid_argument("DiT prompt exceeds 4096 bytes");
    if (prompt.find('\0') != std::string_view::npos)
        throw std::invalid_argument("DiT prompt must not contain embedded NUL bytes");

    std::optional<std::int32_t> from_config;
    if (explicit_class_id.has_value()) {
        const auto v = *explicit_class_id;
        if (v < 0 || v >= static_cast<std::int64_t>(meta.num_classes))
            throw std::invalid_argument("DiT Config class_id is outside [0, num_classes - 1]");
        from_config = static_cast<std::int32_t>(v);
    }

    std::optional<std::int32_t> from_prompt;
    if (!prompt.empty()) {
        if (const auto parsed = parse_canonical_class_index(prompt, meta.num_classes)) {
            from_prompt = *parsed;
        } else if (const auto it = meta.label_to_id.find(std::string(prompt));
                   it != meta.label_to_id.end()) {
            from_prompt = it->second;
        } else {
            throw std::invalid_argument(
                "DiT prompt must be an exact ImageNet label from id2label or class ID 0.." +
                std::to_string(meta.num_classes - 1));
        }
    }

    if (from_prompt.has_value() && from_config.has_value()) {
        if (*from_prompt != *from_config)
            throw std::invalid_argument("DiT prompt class label conflicts with Config class_id");
        return *from_prompt;
    }
    if (from_prompt.has_value())
        return *from_prompt;
    if (from_config.has_value())
        return *from_config;
    throw std::invalid_argument(
        "DiT requires a non-empty ImageNet class-label prompt or Config class_id");
}

std::vector<float> box_muller_latents(std::uint32_t seed, std::size_t count) {
    std::mt19937 rng(seed);
    std::vector<float> out(count);
    constexpr double kScale = 1.0 / 4294967296.0;
    constexpr double kTwoPi = 6.28318530717958647693;
    for (std::size_t i = 0; i < count; i += 2) {
        const double u = (static_cast<double>(rng()) + 0.5) * kScale;
        const double v = (static_cast<double>(rng()) + 0.5) * kScale;
        const double radius = std::sqrt(-2.0 * std::log(u));
        const double angle = kTwoPi * v;
        out[i] = static_cast<float>(radius * std::cos(angle));
        if (i + 1 < count)
            out[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
    return out;
}

} // namespace trtmc::dit
