/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::udop {

inline constexpr std::int32_t kGrid = 14;
inline constexpr std::int32_t kPatches = kGrid * kGrid;
inline constexpr std::int32_t kTextCapacity = 512;
inline constexpr std::int32_t kSource = kTextCapacity + kPatches;
inline constexpr std::int32_t kVocabulary = 33201;
inline constexpr std::int32_t kLayers = 24;
inline constexpr std::int32_t kHeads = 16;
inline constexpr std::int32_t kHeadDim = 64;
inline constexpr std::int32_t kImageSize = 224;
inline constexpr std::int32_t kMaxDecode = 512;

using Box = std::array<double, 4>;

struct LocatedToken {
    std::int32_t id;
    Box box;
};

struct EncoderLayout {
    std::vector<std::int32_t> token_ids, patch_ids, cells, horizontal, vertical;
    std::vector<float> mask;
};

std::int32_t relative_bucket(std::int32_t distance);
EncoderLayout make_layout(const std::vector<LocatedToken>& tokens);

} // namespace trtmc::udop
