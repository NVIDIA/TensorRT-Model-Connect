/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <string_view>

namespace trtmc::allegro {

inline constexpr int kTileFrames = 24;
inline constexpr int kTileSide = 320;
inline constexpr int kStrideFrames = 16;
inline constexpr int kStrideHeight = 200;
inline constexpr int kStrideWidth = 240;

struct Geometry {
    int frames;
    int height;
    int width;
};

void validate_geometry(const Geometry& geometry);
Geometry parse_runtime_config(std::string_view json);
std::string normalize_prompt(std::string_view prompt);

} // namespace trtmc::allegro
