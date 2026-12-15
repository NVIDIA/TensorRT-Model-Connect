/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"

#include <vector>
namespace trtmc::colultravbert {
// Twenty-five row-major 512-pixel tiles, followed by the global view, in NCHW.
std::vector<float> prepare_document(const internal::ImageView&);
} // namespace trtmc::colultravbert
