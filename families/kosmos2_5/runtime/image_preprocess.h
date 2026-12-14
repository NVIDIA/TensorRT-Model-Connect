/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::kosmos2_5 {
struct Kosmos2_5PreprocessConfig {
    std::int32_t input_image_h{1024}, input_image_w{1024};
};
void validate_kosmos2_5_preprocess(const Kosmos2_5PreprocessConfig&);
std::vector<float> preprocess_kosmos2_5_image(const float*, std::int32_t, std::int32_t,
                                              const Kosmos2_5PreprocessConfig&);
} // namespace trtmc::kosmos2_5
