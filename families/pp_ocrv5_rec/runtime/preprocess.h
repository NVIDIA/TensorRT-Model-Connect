/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"

#include <vector>
namespace trtmc::pp_ocrv5_rec {
// RGB HWC -> antialiased RGB CHW, [-1,1], then zero padding to 48x320.
std::vector<float> preprocess(const internal::ImageView& image);
} // namespace trtmc::pp_ocrv5_rec
