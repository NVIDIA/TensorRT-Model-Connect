/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/speech_to_text/runtime/fbank.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace trtmc::speech_to_text;
    std::vector<float> audio(3 * kHop + kWindow, std::numeric_limits<float>::max());
    auto silence = extract_features({audio.data(), audio.size()});
    if (silence.frames != 4 ||
        !std::all_of(silence.values.begin(), silence.values.end(), [](float x) { return x == 0; }))
        return 1;
    for (std::size_t i = 0; i < audio.size(); ++i)
        audio[i] = (i % 5 == 1 ? -1.0F : 1.0F) * std::numeric_limits<float>::max();
    const auto wide = extract_features({audio.data(), audio.size()});
    if (!std::all_of(wide.values.begin(), wide.values.end(),
                     [](float x) { return std::isfinite(x); }))
        return 2;
    audio.back() = std::numeric_limits<float>::infinity();
    try {
        extract_features({audio.data(), audio.size()});
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 3;
}
