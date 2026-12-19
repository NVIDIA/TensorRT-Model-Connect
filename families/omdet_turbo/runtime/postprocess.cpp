/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omdet_turbo/runtime/postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::omdet_turbo {
namespace {

constexpr std::size_t kMaxClassLabelBytes = 8192U;

std::string_view trim_ascii_view(std::string_view value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1U);
}

struct Proposal {
    float score{0.0F};
    std::int32_t query_idx{0};
    std::int32_t class_idx{0};
    internal::PixelBox box{};
};

} // namespace

std::vector<std::string> split_classes(std::string_view prompt, std::int32_t max_classes) {
    if (max_classes <= 0)
        throw std::invalid_argument("omdet_turbo max_classes must be positive");
    std::vector<std::string> classes;
    std::size_t start = 0;
    while (start <= prompt.size()) {
        const auto comma = prompt.find(',', start);
        const auto len = (comma == std::string_view::npos) ? std::string_view::npos : comma - start;
        const std::string_view view = trim_ascii_view(prompt.substr(start, len));
        if (!view.empty()) {
            if (view.size() > kMaxClassLabelBytes) {
                throw std::invalid_argument("omdet_turbo class label exceeds 8192-byte limit");
            }
            if (static_cast<std::int64_t>(classes.size()) >= max_classes) {
                throw std::invalid_argument("omdet_turbo prompt exceeds max_classes (" +
                                            std::to_string(max_classes) + ")");
            }
            classes.emplace_back(view);
        }
        if (comma == std::string_view::npos)
            break;
        start = comma + 1U;
    }
    if (classes.empty())
        throw std::invalid_argument("omdet_turbo prompt contains no class labels");
    return classes;
}

std::string build_task_prompt(const std::vector<std::string>& classes,
                              std::string_view explicit_task) {
    const std::string_view trimmed = trim_ascii_view(explicit_task);
    if (!trimmed.empty()) {
        if (trimmed.size() > kMaxClassLabelBytes)
            throw std::invalid_argument("omdet_turbo explicit task exceeds 8192-byte limit");
        return std::string(trimmed);
    }
    if (classes.empty())
        throw std::invalid_argument("omdet_turbo cannot build a task prompt without classes");
    std::string out = "Detect ";
    for (std::size_t i = 0; i < classes.size(); ++i) {
        if (i > 0)
            out += ", ";
        out += classes[i];
    }
    out.push_back('.');
    return out;
}

float stable_sigmoid(float x) noexcept {
    if (x >= 0.0F) {
        const double z = std::exp(-static_cast<double>(x));
        return static_cast<float>(1.0 / (1.0 + z));
    }
    const double z = std::exp(static_cast<double>(x));
    return static_cast<float>(z / (1.0 + z));
}

double box_iou(const internal::PixelBox& a, const internal::PixelBox& b) noexcept {
    const double ix1 = std::max(static_cast<double>(a.x_min), static_cast<double>(b.x_min));
    const double iy1 = std::max(static_cast<double>(a.y_min), static_cast<double>(b.y_min));
    const double ix2 = std::min(static_cast<double>(a.x_max), static_cast<double>(b.x_max));
    const double iy2 = std::min(static_cast<double>(a.y_max), static_cast<double>(b.y_max));
    const double iw = std::max(0.0, ix2 - ix1);
    const double ih = std::max(0.0, iy2 - iy1);
    const double inter = iw * ih;
    const double area_a =
        std::max(0.0, static_cast<double>(a.x_max) - static_cast<double>(a.x_min)) *
        std::max(0.0, static_cast<double>(a.y_max) - static_cast<double>(a.y_min));
    const double area_b =
        std::max(0.0, static_cast<double>(b.x_max) - static_cast<double>(b.x_min)) *
        std::max(0.0, static_cast<double>(b.y_max) - static_cast<double>(b.y_min));
    const double uni = area_a + area_b - inter;
    return uni > 0.0 ? inter / uni : 0.0;
}

std::vector<internal::GroundedBox>
postprocess_detections(const float* class_logits, const float* coord_boxes,
                       std::int32_t num_queries, const std::vector<std::string>& classes,
                       std::int32_t image_height, std::int32_t image_width, float score_threshold,
                       float nms_threshold, std::int32_t max_num_det) {
    if (class_logits == nullptr || coord_boxes == nullptr)
        throw std::invalid_argument("omdet_turbo postprocess received null buffers");
    if (num_queries <= 0 || classes.empty() || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("omdet_turbo postprocess received invalid dimensions");
    if (!std::isfinite(score_threshold) || score_threshold < 0.0F || score_threshold > 1.0F ||
        !std::isfinite(nms_threshold) || nms_threshold < 0.0F || nms_threshold > 1.0F ||
        max_num_det <= 0) {
        throw std::invalid_argument("omdet_turbo postprocess received invalid thresholds");
    }

    const auto num_classes = static_cast<std::int32_t>(classes.size());
    const std::size_t total_boxes = static_cast<std::size_t>(num_queries) * 4U;
    for (std::size_t i = 0; i < total_boxes; ++i) {
        if (!std::isfinite(coord_boxes[i]))
            throw std::runtime_error("Non-finite OmDet-Turbo box coordinate");
    }

    const std::size_t total_scores =
        static_cast<std::size_t>(num_queries) * static_cast<std::size_t>(num_classes);
    std::vector<Proposal> proposals;
    proposals.reserve(total_scores);
    for (std::int32_t q = 0; q < num_queries; ++q) {
        const float* row =
            class_logits + static_cast<std::size_t>(q) * static_cast<std::size_t>(num_classes);
        for (std::int32_t c = 0; c < num_classes; ++c) {
            const float logit = row[c];
            if (!std::isfinite(logit))
                throw std::runtime_error("Non-finite OmDet-Turbo class logit");
            proposals.push_back(Proposal{stable_sigmoid(logit), q, c, {}});
        }
    }

    const auto cmp_desc = [](const Proposal& lhs, const Proposal& rhs) {
        if (lhs.score != rhs.score)
            return lhs.score > rhs.score;
        if (lhs.query_idx != rhs.query_idx)
            return lhs.query_idx < rhs.query_idx;
        return lhs.class_idx < rhs.class_idx;
    };

    const std::size_t top_k =
        std::min<std::size_t>(static_cast<std::size_t>(max_num_det), proposals.size());
    if (top_k < proposals.size()) {
        std::nth_element(proposals.begin(), proposals.begin() + static_cast<std::ptrdiff_t>(top_k),
                         proposals.end(), cmp_desc);
        proposals.resize(top_k);
    }
    std::sort(proposals.begin(), proposals.end(), cmp_desc);

    const double w_scale = static_cast<double>(image_width);
    const double h_scale = static_cast<double>(image_height);
    std::vector<Proposal> filtered;
    filtered.reserve(proposals.size());
    for (auto prop : proposals) {
        if (prop.score <= score_threshold)
            continue;
        const float* b = coord_boxes + static_cast<std::size_t>(prop.query_idx) * 4U;
        const double cx = static_cast<double>(b[0]);
        const double cy = static_cast<double>(b[1]);
        const double bw = static_cast<double>(b[2]);
        const double bh = static_cast<double>(b[3]);
        prop.box.x_min = static_cast<float>((cx - 0.5 * bw) * w_scale);
        prop.box.y_min = static_cast<float>((cy - 0.5 * bh) * h_scale);
        prop.box.x_max = static_cast<float>((cx + 0.5 * bw) * w_scale);
        prop.box.y_max = static_cast<float>((cy + 0.5 * bh) * h_scale);
        filtered.push_back(prop);
    }

    // Per-class greedy NMS matching torchvision.ops.batched_nms (before clipping).
    // Bucket retained boxes by class so candidates only compare against the same class.
    std::vector<Proposal> kept;
    kept.reserve(filtered.size());
    std::vector<std::vector<std::size_t>> kept_by_class(static_cast<std::size_t>(num_classes));
    for (const auto& cand : filtered) {
        auto& bucket = kept_by_class[static_cast<std::size_t>(cand.class_idx)];
        bool suppressed = false;
        for (std::size_t idx : bucket) {
            if (box_iou(kept[idx].box, cand.box) > static_cast<double>(nms_threshold)) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            bucket.push_back(kept.size());
            kept.push_back(cand);
        }
    }

    const float max_x = static_cast<float>(image_width);
    const float max_y = static_cast<float>(image_height);
    std::vector<internal::GroundedBox> results;
    results.reserve(kept.size());
    for (const auto& item : kept) {
        internal::GroundedBox det;
        det.box.x_min = std::clamp(item.box.x_min, 0.0F, max_x);
        det.box.y_min = std::clamp(item.box.y_min, 0.0F, max_y);
        det.box.x_max = std::clamp(item.box.x_max, 0.0F, max_x);
        det.box.y_max = std::clamp(item.box.y_max, 0.0F, max_y);
        det.label = classes[static_cast<std::size_t>(item.class_idx)];
        det.confidence = item.score;
        results.push_back(std::move(det));
    }
    return results;
}

} // namespace trtmc::omdet_turbo
