/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/task.h"

#include <vector>
namespace trtmc::colqwen2 {
std::vector<float> preprocess(Span<const float>, int, int, const std::vector<float>&,
                              const std::vector<float>&);
}
