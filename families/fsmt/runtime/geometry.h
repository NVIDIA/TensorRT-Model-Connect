/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc::fsmt {

inline void require_encoder_geometry(const std::vector<std::int64_t>& shape, std::int64_t rows,
                                     std::int64_t width) {
    if (shape.size() != 2 || shape[0] != rows || shape[1] != width)
        throw std::invalid_argument("Unexpected FSMT encoder hidden shape");
}

inline std::vector<std::int32_t> source_attention_mask(const std::vector<std::int32_t>& ids,
                                                       bool text_input) {
    std::vector<std::int32_t> mask(ids.size(), 1);
    if (!text_input)
        std::transform(ids.begin(), ids.end(), mask.begin(),
                       [](std::int32_t id) { return id != 1; });
    return mask;
}

} // namespace trtmc::fsmt
