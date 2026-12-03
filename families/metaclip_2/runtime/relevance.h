/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::metaclip_2 {

inline float relevance_logit(const std::vector<float>& image, const std::vector<float>& text,
                             float scale) {
    if (image.size() != text.size())
        throw std::invalid_argument("MetaCLIP 2 embedding widths differ");
    double image_squared = 0.0;
    double text_squared = 0.0;
    double dot = 0.0;
    for (std::size_t i = 0; i < image.size(); ++i) {
        const double a = image[i];
        const double b = text[i];
        image_squared += a * a;
        text_squared += b * b;
        dot += a * b;
    }
    if (!std::isfinite(image_squared) || !std::isfinite(text_squared) || image_squared == 0.0 ||
        text_squared == 0.0)
        throw std::runtime_error("MetaCLIP 2 requires finite embeddings with nonzero norm");
    const double logit = scale * (dot / std::sqrt(image_squared * text_squared));
    if (!std::isfinite(logit) || std::abs(logit) > std::numeric_limits<float>::max())
        throw std::runtime_error("MetaCLIP 2 produced an invalid relevance logit");
    return static_cast<float>(logit);
}

} // namespace trtmc::metaclip_2
