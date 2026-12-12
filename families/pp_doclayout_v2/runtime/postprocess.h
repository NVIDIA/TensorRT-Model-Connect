/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/task.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace trtmc::pp_doclayout_v2 {

inline constexpr int kImageSize = 800;
inline constexpr int kMaxImageSide = 16384;
inline constexpr int kQueries = 300;
inline constexpr int kClasses = 25;
inline constexpr int kOrderClasses = 20;
inline constexpr int kTokens = kQueries + 2;

struct OrderInputs {
    std::array<std::int32_t, kTokens> token_ids, position_ids;
    std::array<std::int32_t, kTokens * 6> spatial_ids{};
    std::array<std::int32_t, kQueries> label_ids;
    std::array<float, kTokens * 2> centers{}, extents;
    std::array<float, kTokens> attention_mask;
};

struct Candidate {
    DetectionBox box;
    std::size_t slot;
};

struct Regions {
    std::vector<Candidate> candidates;
    OrderInputs order;
};

// HWC normalized RGB in, CHW normalized RGB out.
std::vector<float> prepare_image(const float* rgb, int height, int width);
Regions prepare_regions(std::span<const float> logits, std::span<const float> boxes,
                        std::span<const float, kClasses> thresholds,
                        std::span<const std::int32_t, kClasses> mapping);
std::vector<std::size_t> reading_ranks(std::span<const float> logits, std::size_t queries);
DetectionBox scale_box(DetectionBox box, int height, int width);

} // namespace trtmc::pp_doclayout_v2
