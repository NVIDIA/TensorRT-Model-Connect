/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::bit {

inline constexpr std::int32_t kClasses = 1000;

std::vector<std::string> parse_labels(const std::vector<char>& metadata);

} // namespace trtmc::bit
