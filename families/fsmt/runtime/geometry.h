/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc::fsmt {

inline void require_encoder_geometry(const std::vector<std::int64_t>& shape, std::int64_t rows,
                                     std::int64_t width) {
    if (shape.size() != 2 || shape[0] != rows || shape[1] != width)
        throw std::invalid_argument("Unexpected FSMT encoder hidden shape");
}

} // namespace trtmc::fsmt
