/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/layout.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::udop {
namespace {

std::int32_t patch_axis(double low, double high) {
    const auto center = (static_cast<float>(low) + static_cast<float>(high)) * 0.5F;
    return static_cast<std::int32_t>(std::clamp(center * kGrid, 0.0F, kGrid - 1.0F));
}

Box patch_box(std::int32_t patch) {
    const auto row = static_cast<float>(patch / kGrid);
    const auto col = static_cast<float>(patch % kGrid);
    return {col / kGrid, row / kGrid, (col + 1) / kGrid, (row + 1) / kGrid};
}

void validate_token(const LocatedToken& token) {
    if (token.id < 0 || token.id >= kVocabulary)
        throw std::invalid_argument("UDOP token id is outside the checkpoint's vocabulary");
    for (double coordinate : token.box) {
        if (!std::isfinite(coordinate) || coordinate < 0.0 || coordinate > 1000.0)
            throw std::invalid_argument("UDOP box coordinates must be finite and in [0, 1000]");
    }
    if (token.box[0] > token.box[2] || token.box[1] > token.box[3])
        throw std::invalid_argument("UDOP box corners are out of order");
}

std::array<std::int32_t, 201> spatial_buckets() {
    std::array<std::int32_t, 201> lookup{};
    for (std::int32_t d = -100; d <= 100; ++d)
        lookup[d + 100] = relative_bucket(d);
    return lookup;
}

void add_spatial_inputs(EncoderLayout& layout, const std::vector<Box>& boxes) {
    const auto lookup = spatial_buckets();
    for (std::int32_t axis = 0; axis < 2; ++axis) {
        auto& bias = axis == 0 ? layout.horizontal : layout.vertical;
        std::vector<double> centers;
        centers.reserve(boxes.size());
        for (const auto& box : boxes)
            centers.push_back((box[axis] + box[axis + 2]) * 0.5);
        for (std::size_t query = 0; query < centers.size(); ++query) {
            for (std::size_t key = 0; key < centers.size(); ++key) {
                const auto distance =
                    static_cast<std::int32_t>((centers[key] - centers[query]) * 100.0);
                bias[query * kSource + key] = lookup[std::clamp(distance, -100, 100) + 100];
            }
        }
    }
}

} // namespace

std::int32_t relative_bucket(std::int32_t distance) {
    const auto bounded = std::clamp(distance, -100, 100);
    const auto magnitude = std::abs(bounded);
    const auto bucket = magnitude < 8
                            ? magnitude
                            : std::min(15, 8 + static_cast<int>(std::log(magnitude / 8.0F) /
                                                                std::log(12.5F) * 8.0F));
    return (bounded > 0 ? 16 : 0) + bucket;
}

EncoderLayout make_layout(const std::vector<LocatedToken>& tokens) {
    if (tokens.empty() || tokens.size() > kTextCapacity)
        throw std::invalid_argument("UDOP expects 1 to 512 text tokens including separators");
    EncoderLayout layout;
    layout.token_ids.assign(kSource, kVocabulary);
    layout.patch_ids.assign(kSource, kPatches);
    layout.cells.resize(4 * kSource);
    layout.horizontal.resize(kSource * kSource);
    layout.vertical.resize(kSource * kSource);
    layout.mask.assign(kSource, -std::numeric_limits<float>::max());

    std::vector<Box> boxes;
    boxes.reserve(kSource);
    std::array<bool, kPatches> claimed{};
    for (std::size_t row = 0; row < tokens.size(); ++row) {
        const auto& token = tokens[row];
        validate_token(token);
        const auto& box = token.box;
        const auto patch = patch_axis(box[0], box[2]) + kGrid * patch_axis(box[1], box[3]);
        claimed[patch] = true;
        // Patch removal includes sentinel boxes, even though those tokens
        // receive no patch embedding themselves.
        const double sum = box[0] + box[1] + box[2] + box[3];
        if (sum != 0.0 && sum != 4.0)
            layout.patch_ids[row] = patch;
        layout.token_ids[row] = token.id;
        boxes.push_back(box);
    }
    for (std::int32_t patch = 0; patch < kPatches; ++patch) {
        if (!claimed[patch]) {
            layout.patch_ids[boxes.size()] = patch;
            boxes.push_back(patch_box(patch));
        }
    }
    for (std::size_t row = 0; row < boxes.size(); ++row) {
        layout.mask[row] = 0.0F;
        for (std::size_t coordinate = 0; coordinate < 4; ++coordinate) {
            const auto clamped = std::clamp(boxes[row][coordinate], 0.0, 1.0);
            layout.cells[coordinate * kSource + row] = static_cast<std::int32_t>(clamped * 1023.0);
        }
    }
    add_spatial_inputs(layout, boxes);
    return layout;
}

} // namespace trtmc::udop
