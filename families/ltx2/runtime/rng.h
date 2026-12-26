/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

namespace trtmc::ltx2 {

inline std::uint32_t sampling_seed(std::int64_t value) {
    if (value < 0 || value > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
        throw std::invalid_argument("LTX-2 seed must be in [0,4294967295]");
    return static_cast<std::uint32_t>(value);
}

// NumPy legacy RandomState uses MT19937 with this 53-bit uniform conversion
// and the polar Gaussian pair, including a cached first coordinate.
class NormalGenerator {
  public:
    explicit NormalGenerator(std::uint32_t seed) : engine_(seed) {}

    double normal() {
        if (cached_) {
            cached_ = false;
            return cached_value_;
        }
        double x, y, radius;
        do {
            x = 2.0 * uniform() - 1.0;
            y = 2.0 * uniform() - 1.0;
            radius = x * x + y * y;
        } while (radius >= 1.0 || radius == 0.0);
        const double scale = std::sqrt(-2.0 * std::log(radius) / radius);
        cached_value_ = x * scale;
        cached_ = true;
        return y * scale;
    }

  private:
    double uniform() {
        const auto a = engine_() >> 5;
        const auto b = engine_() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) / 9007199254740992.0;
    }
    std::mt19937 engine_;
    bool cached_{false};
    double cached_value_{0.0};
};

} // namespace trtmc::ltx2
