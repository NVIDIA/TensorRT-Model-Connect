/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <vector>
namespace trtmc::granite4_vision {
std::vector<float> preprocess(const float*, int, int, const std::vector<float>&,
                              const std::vector<float>&);
}
