/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/conditional_detr/runtime/box_decode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace trtmc::conditional_detr {

std::vector<DetectionBox> decode_boxes(Span<const float> logits, Span<const float> boxes,
                                       std::int32_t num_queries, std::int32_t num_classes,
                                       std::int32_t height, std::int32_t width) {
    if (num_queries <= 0 || num_classes <= 0 || height <= 0 || width <= 0 ||
        logits.size() != static_cast<std::size_t>(num_queries) * num_classes ||
        boxes.size() != static_cast<std::size_t>(num_queries) * 4)
        throw std::invalid_argument("Conditional DETR head or image dimensions are invalid");

    if (std::any_of(logits.begin(), logits.end(),
                    [](float value) { return !std::isfinite(value); }) ||
        std::any_of(boxes.begin(), boxes.end(), [](float value) {
            return !std::isfinite(value) || value < 0.F || value > 1.F;
        }))
        throw std::invalid_argument("Conditional DETR head returned invalid logits or boxes");

    constexpr float kThreshold = 0.4F;
    constexpr std::size_t kTopK = 100;
    struct Candidate {
        float score;
        std::size_t index;
    };
    std::vector<Candidate> candidates;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        const float logit = logits[index];
        const float exponential = std::exp(-std::abs(logit));
        const float score = (logit >= 0.F ? 1.F : exponential) / (1.F + exponential);
        if (score > kThreshold)
            candidates.push_back({score, index});
    }
    const auto keep = std::min(candidates.size(), kTopK);
    std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(),
                      [](const Candidate& left, const Candidate& right) {
                          if (left.score != right.score)
                              return left.score > right.score;
                          return left.index < right.index;
                      });

    std::vector<DetectionBox> result;
    result.reserve(keep);
    for (std::size_t rank = 0; rank < keep; ++rank) {
        const auto [score, index] = candidates[rank];
        const auto label = static_cast<std::int32_t>(index % num_classes);
        const Span<const float> box{boxes.data() + (index / num_classes) * 4, 4};
        const float half_w = box[2] * 0.5F;
        const float half_h = box[3] * 0.5F;
        result.push_back({(box[0] - half_w) * width, (box[1] - half_h) * height,
                          (box[0] + half_w) * width, (box[1] + half_h) * height, score, label});
    }
    return result;
}

} // namespace trtmc::conditional_detr
