/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <vector>

namespace trtmc::idefics {
std::vector<float> preprocess(const float* pixels, std::size_t count, std::size_t height,
                              std::size_t width, int size);
} // namespace trtmc::idefics
