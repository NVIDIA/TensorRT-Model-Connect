/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/task.h"

#include <cstdint>
#include <vector>

namespace trtmc::lw_detr {

std::vector<DetectionBox> decode_boxes(Span<const float> logits, Span<const float> boxes,
                                       std::int32_t num_queries, std::int32_t num_classes,
                                       std::int32_t height, std::int32_t width,
                                       float score_threshold = 0.5F, std::int32_t top_k = 100);

} // namespace trtmc::lw_detr
