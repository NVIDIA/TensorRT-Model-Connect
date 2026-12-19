/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lw_detr/runtime/box_decode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::lw_detr {

namespace {

float checked_coordinate(double value) {
    constexpr auto kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(value) || value < -kFloatMax || value > kFloatMax)
        throw std::invalid_argument("LW-DETR decoded box coordinate exceeds float32 range");
    return static_cast<float>(value);
}

} // namespace

std::vector<DetectionBox> decode_boxes(Span<const float> logits, Span<const float> boxes,
                                       std::int32_t num_queries, std::int32_t num_classes,
                                       std::int32_t height, std::int32_t width,
                                       float score_threshold, std::int32_t top_k) {
    if (num_queries <= 0 || num_classes <= 0 || height <= 0 || width <= 0 || top_k <= 0 ||
        !std::isfinite(score_threshold) || score_threshold < 0.F || score_threshold > 1.F)
        throw std::invalid_argument("LW-DETR decode dimensions or threshold are invalid");

    const auto queries = static_cast<std::size_t>(num_queries);
    const auto classes = static_cast<std::size_t>(num_classes);
    if (queries > std::numeric_limits<std::size_t>::max() / classes ||
        queries > std::numeric_limits<std::size_t>::max() / 4U ||
        logits.size() != queries * classes || boxes.size() != queries * 4U)
        throw std::invalid_argument("LW-DETR head output sizes do not match configuration");

    if (std::any_of(logits.begin(), logits.end(), [](float v) { return !std::isfinite(v); }))
        throw std::invalid_argument("LW-DETR logits contain non-finite values");
    for (std::size_t q = 0; q < queries; ++q) {
        const float cx = boxes[q * 4U + 0U];
        const float cy = boxes[q * 4U + 1U];
        const float bw = boxes[q * 4U + 2U];
        const float bh = boxes[q * 4U + 3U];
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) || !std::isfinite(bh) ||
            bw < 0.F || bh < 0.F)
            throw std::invalid_argument(
                "LW-DETR pred_boxes contain invalid coordinates or extents");
    }

    struct Candidate {
        float score;
        std::size_t index;
    };
    const auto better = [](const Candidate& left, const Candidate& right) {
        if (left.score != right.score)
            return left.score > right.score;
        return left.index < right.index;
    };
    const auto cap = static_cast<std::size_t>(top_k);
    std::vector<Candidate> candidates;
    candidates.reserve(std::min(cap, logits.size()));
    for (std::size_t index = 0; index < logits.size(); ++index) {
        const double logit = static_cast<double>(logits[index]);
        const double exp_neg = std::exp(-std::abs(logit));
        const float score = static_cast<float>((logit >= 0.0 ? 1.0 : exp_neg) / (1.0 + exp_neg));
        if (!(score > score_threshold))
            continue;
        const Candidate entry{score, index};
        if (candidates.size() < cap) {
            candidates.push_back(entry);
            std::push_heap(candidates.begin(), candidates.end(), better);
        } else if (better(entry, candidates.front())) {
            std::pop_heap(candidates.begin(), candidates.end(), better);
            candidates.back() = entry;
            std::push_heap(candidates.begin(), candidates.end(), better);
        }
    }

    std::sort_heap(candidates.begin(), candidates.end(), better);
    const std::size_t keep = candidates.size();

    const double img_w = static_cast<double>(width);
    const double img_h = static_cast<double>(height);
    std::vector<DetectionBox> result;
    result.reserve(keep);
    for (std::size_t rank = 0; rank < keep; ++rank) {
        const auto [score, index] = candidates[rank];
        const auto label = static_cast<std::int32_t>(index % classes);
        const std::size_t query_idx = index / classes;
        const double cx = static_cast<double>(boxes[query_idx * 4U + 0U]);
        const double cy = static_cast<double>(boxes[query_idx * 4U + 1U]);
        const double half_w = static_cast<double>(boxes[query_idx * 4U + 2U]) * 0.5;
        const double half_h = static_cast<double>(boxes[query_idx * 4U + 3U]) * 0.5;
        const float x_min = checked_coordinate((cx - half_w) * img_w);
        const float y_min = checked_coordinate((cy - half_h) * img_h);
        const float x_max = checked_coordinate((cx + half_w) * img_w);
        const float y_max = checked_coordinate((cy + half_h) * img_h);
        result.push_back(
            {x_min, y_min, std::max(x_min, x_max), std::max(y_min, y_max), score, label});
    }
    return result;
}

} // namespace trtmc::lw_detr
