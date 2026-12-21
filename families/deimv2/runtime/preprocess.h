/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"

#include <vector>
namespace trtmc::deimv2 {
// RGB HWC -> antialiased normalized RGB CHW at 640x640.
std::vector<float> preprocess(const internal::ImageView& image);
} // namespace trtmc::deimv2
