/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::clvp {
inline constexpr std::int32_t kSpeechStart = 8192;
inline constexpr std::int32_t kSpeechStop = 8193;
inline constexpr std::int32_t kSilence = 83;

template <typename NextCode>
std::vector<std::int32_t> generate_codes(std::size_t max_codes, NextCode next_code) {
    std::vector<std::int32_t> history{kSpeechStart};
    for (std::size_t step = 0; step <= max_codes; ++step) {
        const auto code = next_code(history);
        if (code == kSpeechStop) {
            history.erase(history.begin());
            history.resize(max_codes, kSilence);
            std::copy_n(std::array<std::int32_t, 3>{45, 45, 248}.begin(), 3, history.end() - 3);
            return history;
        }
        if (step == max_codes)
            break;
        history.push_back(code);
    }
    return {};
}
} // namespace trtmc::clvp
