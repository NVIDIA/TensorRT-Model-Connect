/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <cstdint>
#include <vector>

namespace trtmc::big_bird {

inline constexpr std::int32_t kMaxSequenceLength = 4096;

std::vector<float> attention_bias(Span<const std::uint8_t> keep, Span<const std::uint8_t> blocked);

} // namespace trtmc::big_bird
