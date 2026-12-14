/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::pp_formulanet {
struct PPFormulaNetPreprocessConfig {
    std::int32_t input_image_h{768}, input_image_w{768};
    std::vector<double> image_mean{0.7931, 0.7931, 0.7931};
    std::vector<double> image_std{0.1738, 0.1738, 0.1738};
};
void validate_pp_formulanet_preprocess(const PPFormulaNetPreprocessConfig&);
// Native-resolution float32 RGB HWC in [0,1], quantized to uint8 then normalized CHW.
std::vector<float> preprocess_pp_formulanet_image(const float*, std::int32_t, std::int32_t,
                                                  const PPFormulaNetPreprocessConfig&);
} // namespace trtmc::pp_formulanet
