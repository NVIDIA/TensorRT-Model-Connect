/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <vector>

namespace trtmc::deepseek_vl {
std::vector<float> preprocess(const internal::ImageView& image);
} // namespace trtmc::deepseek_vl
