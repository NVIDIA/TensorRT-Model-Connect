/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <cstdint>
#include <vector>

namespace trtmc::bit {

inline constexpr std::int32_t kImageSide = 448;

std::vector<float> preprocess(Span<const std::uint8_t> image, std::int32_t height,
                              std::int32_t width, std::int32_t side = kImageSide);

} // namespace trtmc::bit
