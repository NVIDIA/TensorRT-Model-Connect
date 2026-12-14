/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/text.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace trtmc::pp_ocrv6_rec {
inline TextResult decode_ctc(const float* probabilities, size_t rows,
                             const std::vector<std::string>& characters) {
    if (!probabilities || rows == 0 || characters.size() < 2)
        throw std::invalid_argument(
            "pp_ocrv6_rec requires prediction rows and a character vocabulary");
    TextResult result;
    size_t previous = 0;
    for (size_t row = 0; row < rows; ++row) {
        size_t best = 0;
        const auto* scores = probabilities + row * characters.size();
        for (size_t id = 0; id < characters.size(); ++id) {
            if (!std::isfinite(scores[id]) || scores[id] < 0 || scores[id] > 1)
                throw std::runtime_error("pp_ocrv6_rec invalid character probability");
            if (scores[id] > scores[best])
                best = id;
        }
        if (best != 0 && best != previous) {
            result.text += characters[best];
            result.token_ids.push_back(static_cast<int32_t>(best));
        }
        previous = best;
    }
    return result;
}
} // namespace trtmc::pp_ocrv6_rec
