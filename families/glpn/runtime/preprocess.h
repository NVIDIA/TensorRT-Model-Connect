/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <vector>

namespace trtmc::glpn {

std::vector<float> preprocess(const internal::ImageView& image, std::uint32_t height,
                              std::uint32_t width);

} // namespace trtmc::glpn
