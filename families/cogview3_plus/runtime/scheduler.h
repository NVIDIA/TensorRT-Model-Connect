/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace trtmc::cogview3_plus {
struct ScheduleStep {
    int32_t time{};
    float root_alpha{}, root_beta{}, a{}, b{};
};
inline void advance(std::vector<float>& sample, const std::vector<float>& prediction,
                    const ScheduleStep& step) {
    if (sample.empty() || sample.size() != prediction.size())
        throw std::invalid_argument("cogview3_plus scheduler geometry is invalid");
    for (size_t i = 0; i < sample.size(); ++i) {
        float original = step.root_alpha * sample[i] - step.root_beta * prediction[i];
        sample[i] = step.a * sample[i] + step.b * original;
    }
}
} // namespace trtmc::cogview3_plus
