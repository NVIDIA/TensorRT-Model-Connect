/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::dit {

inline constexpr std::size_t kMaxRuntimeJsonBytes = 8U * 1024U * 1024U;
inline constexpr std::size_t kMaxTransformerPlanBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kMaxVaePlanBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::int32_t kDitNumClasses = 1000;

enum class PredictionType {
    Epsilon,
    Sample,
    VPrediction,
};

enum class TimestepSpacing {
    Leading,
};

struct SchedulerParams {
    std::int32_t num_train_timesteps{1000};
    bool clip_sample{false};
    double clip_sample_range{1.0};
    bool set_alpha_to_one{true};
    std::int32_t steps_offset{0};
    PredictionType prediction_type{PredictionType::Epsilon};
    TimestepSpacing timestep_spacing{TimestepSpacing::Leading};
    std::vector<double> alphas_cumprod;
};

struct RuntimeMetadata {
    std::int32_t image_size{256};
    std::int32_t latent_size{32};
    std::int32_t latent_channels{4};
    std::int32_t num_classes{kDitNumClasses};
    double vae_scaling_factor{0.18215};
    std::unordered_map<std::string, std::int32_t> label_to_id;
    SchedulerParams scheduler;

    std::size_t latent_element_count() const noexcept {
        return static_cast<std::size_t>(latent_channels) * static_cast<std::size_t>(latent_size) *
               static_cast<std::size_t>(latent_size);
    }

    std::size_t image_pixel_count() const noexcept {
        return static_cast<std::size_t>(image_size) * static_cast<std::size_t>(image_size);
    }
};

RuntimeMetadata parse_runtime_metadata(const char* data, std::size_t size);

std::int32_t resolve_class_id(const RuntimeMetadata& meta, std::string_view prompt,
                              std::optional<std::int64_t> explicit_class_id);

std::vector<float> box_muller_latents(std::uint32_t seed, std::size_t count);

} // namespace trtmc::dit
