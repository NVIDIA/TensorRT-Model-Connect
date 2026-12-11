/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <vector>

namespace trtmc::unlimited_ocr {

struct ImageViews {
    std::vector<float> global;
    std::vector<std::vector<float>> local;
    std::int32_t columns{0};
    std::int32_t rows{0};
};

ImageViews prepare_views(const internal::ImageView& image);

} // namespace trtmc::unlimited_ocr
