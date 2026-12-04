/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <vector>
namespace trtmc::granite_speech_plus {
struct MelConfig {
    std::vector<float> window, filters;
};
std::vector<float> mel_features(const float*, int, const MelConfig&);
} // namespace trtmc::granite_speech_plus
