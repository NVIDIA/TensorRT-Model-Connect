/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <vector>
namespace trtmc::dfine {
std::vector<float> preprocess(const float* pixels, int height, int width);
}
