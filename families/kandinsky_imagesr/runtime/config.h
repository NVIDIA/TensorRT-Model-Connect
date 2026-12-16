/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/config.h"

#include <cstdint>
#include <map>
#include <string_view>
#include <vector>

namespace trtmc::kandinsky_imagesr {

constexpr std::int32_t kMaxTileSize = 2048;
constexpr std::int32_t kMaxDitChunks = 64;
constexpr std::uint32_t kMaxInputDim = 16384;
constexpr std::size_t kMaxOutputPixels = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxTileCount = 1024;
constexpr double kTimestepMatchTol = 1e-6;

struct RuntimeConfig {
    std::int32_t tile_size{1024};
    std::int32_t latent_size{128};
    std::int32_t latent_channels{16};
    std::int32_t seq_len{4096};
    std::int32_t model_dim{2560};
    std::int32_t num_dit_chunks{5};
    double default_overlap{0.25};
    std::vector<std::int32_t> upscale_factors;
    std::int32_t default_upscale_factor{4};
    std::map<std::int32_t, double> one_step_t_by_factor;
    std::vector<double> baked_timesteps;
};

struct ResolvedRequestConfig {
    std::int32_t upscale_factor{4};
    std::int32_t timestep_index{0};
    double timestep{0.244};
    double overlap{0.25};
};

RuntimeConfig parse_runtime_config(std::string_view json_text);

void validate_provenance_json(std::string_view json_text, const RuntimeConfig& cfg);

std::vector<internal::ConfigField> make_config_fields(const RuntimeConfig& config);

ResolvedRequestConfig resolve_request_config(const RuntimeConfig& runtime_cfg,
                                             Span<const internal::ConfigField> fields,
                                             internal::ConfigView supplied);

} // namespace trtmc::kandinsky_imagesr
