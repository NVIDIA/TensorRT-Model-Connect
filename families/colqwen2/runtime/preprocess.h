/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/task.h"

#include <cstdint>
#include <vector>
namespace trtmc::colqwen2 {
std::vector<float> preprocess(Span<const float>, int, int, const std::vector<float>&,
                              const std::vector<float>&);
std::vector<float> preprocess(Span<const std::uint8_t>, int, int, const std::vector<float>&,
                              const std::vector<float>&);
} // namespace trtmc::colqwen2
