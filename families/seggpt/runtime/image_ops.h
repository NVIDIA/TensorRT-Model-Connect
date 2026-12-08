/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::seggpt {

std::vector<std::uint8_t> resize_bicubic_rgb8(const std::uint8_t* pixels, std::int32_t height,
                                              std::int32_t width, std::int32_t out_height,
                                              std::int32_t out_width);

std::vector<std::int32_t> exemplar_nearest_indices(std::int32_t input_size,
                                                   std::int32_t output_size);

std::vector<std::int32_t> segmentation_nearest_indices(std::int32_t input_size,
                                                       std::int32_t output_size);

} // namespace trtmc::seggpt
