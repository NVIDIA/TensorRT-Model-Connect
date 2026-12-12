/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_doclayout_v2/runtime/postprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("PP-DocLayoutV2 test failed");
}
} // namespace

int main() {
    namespace layout = trtmc::pp_doclayout_v2;
    const std::array pixel{0.F, 0.5F, 1.F};
    const auto prepared = layout::prepare_image(pixel.data(), 1, 1);
    const auto plane = layout::kImageSize * layout::kImageSize;
    check(prepared.size() == 3 * plane);
    for (std::size_t index = 0; index < plane; ++index) {
        check(prepared[index] == 0.F);
        check(std::abs(prepared[index + plane] - 128.F / 255.F) < 1e-7F);
        check(prepared[index + 2 * plane] == 1.F);
    }

    // Torchvision bicubic without antialiasing, interpolating a black-to-white edge.
    const std::array edge{0.F, 0.F, 0.F, 1.F, 1.F, 1.F};
    const auto resized_edge = layout::prepare_image(edge.data(), 1, 2);
    check(std::abs(resized_edge[300] - 58.F / 255.F) < 1e-7F);
    check(std::abs(resized_edge[475] - 181.F / 255.F) < 1e-7F);

    // Torchvision rounds and clamps the horizontal U8 pass before resampling rows.
    const std::array contrast{0.F, 0.F, 1.F, 1.F, 1.F, 0.F, 1.F, 0.F, 0.F, 1.F, 0.F, 1.F};
    std::array<float, contrast.size() * 3> rgb{};
    for (std::size_t i = 0; i < contrast.size(); ++i)
        std::fill_n(rgb.begin() + 3 * i, 3, contrast[i]);
    const auto resized_contrast = layout::prepare_image(rgb.data(), 3, 4);
    check(std::abs(resized_contrast[332 * layout::kImageSize + 20] - 223.F / 255.F) < 1e-7F);

    // The second slot precedes the first when the first slot votes against it.
    const std::array<float, 4> logits{-100.F, -10.F, 100.F, -100.F};
    const auto ranks = layout::reading_ranks(logits, 2);
    check(ranks == std::vector<std::size_t>{1, 0});

    std::array<float, layout::kQueries * layout::kClasses> classes{};
    classes.fill(-9.F);
    classes[0] = 7.F;
    std::array<float, layout::kQueries * 4> boxes{};
    boxes[0] = 0.5F;
    boxes[1] = 0.625F;
    boxes[2] = 0.25F;
    boxes[3] = 0.5F;
    std::array<float, layout::kClasses> thresholds{};
    thresholds.fill(0.6F);
    std::array<std::int32_t, layout::kClasses> mapping{};
    mapping[0] = 4;
    const auto regions = layout::prepare_regions(classes, boxes, thresholds, mapping);
    const auto& order = regions.order;
    check(order.token_ids[0] == 0 && order.token_ids[1] == 3 && order.token_ids[2] == 2);
    check(order.token_ids[3] == 1 && order.position_ids[3] == 1);
    check(order.label_ids[0] == 4 && order.spatial_ids[6] == 375 && order.spatial_ids[7] == 375);
    check(order.attention_mask[2] == 0.F && order.attention_mask[3] < -1e10F);

    // The official CPU argsort orders this 300-slot mask as [2, 0, 5, 7, ...].
    classes.fill(-9.F);
    const std::array<std::size_t, 4> valid_slots{0, 2, 5, 7};
    for (std::size_t i = 0; i < valid_slots.size(); ++i) {
        classes[valid_slots[i] * layout::kClasses + i + 1] = 7.F;
        mapping[i + 1] = static_cast<std::int32_t>(i + 1);
    }
    const auto tied = layout::prepare_regions(classes, boxes, thresholds, mapping);
    const std::array<std::int32_t, 4> expected_labels{2, 1, 3, 4};
    check(std::equal(expected_labels.begin(), expected_labels.end(), tied.order.label_ids.begin()));
}
