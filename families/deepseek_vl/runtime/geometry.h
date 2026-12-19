/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

namespace trtmc::deepseek_vl {
inline constexpr std::int32_t kImageSize = 384;
inline constexpr std::int32_t kImageTokens = 576;
inline constexpr std::int32_t kImageId = 100015;
inline constexpr std::int32_t kEosId = 100001;
inline constexpr std::int32_t kVocabulary = 102400;
inline constexpr std::int32_t kWidth = 2048;
inline constexpr std::int32_t kLayers = 24;
inline constexpr std::int32_t kKvHeads = 16;
inline constexpr std::int32_t kHeadDim = 128;
inline constexpr std::int32_t kMaximumContext = 2048;
} // namespace trtmc::deepseek_vl
