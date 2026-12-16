/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/allegro/runtime/request_config.h"
#include "trtmc/task.h"

#include <functional>
#include <vector>

namespace trtmc::allegro {

inline constexpr int kLatentChannels = 4;
inline constexpr int kTemporalScale = 4;
inline constexpr int kSpatialScale = 8;
inline constexpr float kVaeScale = 0.13F;

// Accept one contiguous CTHW latent tile and return one CTHW RGB tile.
using TileDecoder = std::function<std::vector<float>(float*)>;
ImageResult assemble_frames(const Geometry& geometry, const std::vector<float>& latents,
                            const TileDecoder& decode_tile);

} // namespace trtmc::allegro
