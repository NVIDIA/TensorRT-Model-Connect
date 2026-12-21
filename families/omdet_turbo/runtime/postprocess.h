/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/perception.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::omdet_turbo {

std::vector<std::string> split_classes(std::string_view prompt, std::int32_t max_classes);

std::string build_task_prompt(const std::vector<std::string>& classes,
                              std::string_view explicit_task);

float stable_sigmoid(float x) noexcept;

double box_iou(const internal::PixelBox& a, const internal::PixelBox& b) noexcept;

std::vector<internal::GroundedBox>
postprocess_detections(const float* class_logits, const float* coord_boxes,
                       std::int32_t num_queries, const std::vector<std::string>& classes,
                       std::int32_t image_height, std::int32_t image_width, float score_threshold,
                       float nms_threshold, std::int32_t max_num_det);

} // namespace trtmc::omdet_turbo
