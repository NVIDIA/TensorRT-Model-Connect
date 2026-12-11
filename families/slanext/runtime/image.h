/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/language.h"

#include <vector>

namespace trtmc::slanext {

inline constexpr int kImageSize = 512;
std::vector<float> preprocess(const internal::ImageView& image);

} // namespace trtmc::slanext
