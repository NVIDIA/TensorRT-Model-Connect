/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/lerobot_pi05/runtime/request.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

trtmc::lerobot_pi05::NoiseOptions parse(double value) {
    const trtmc::internal::ConfigEntry config[] = {
        {"noise", trtmc::Span<const double>{&value, 1}},
    };
    return trtmc::lerobot_pi05::parse_options(config, 1);
}

} // namespace

int main() {
    const double limit = std::numeric_limits<float>::max();
    const double infinity = std::numeric_limits<double>::infinity();
    for (const double value :
         {std::nextafter(limit, infinity), std::nextafter(-limit, -infinity), 1e40, -1e40, infinity,
          -infinity, std::numeric_limits<double>::quiet_NaN()}) {
        try {
            (void)parse(value);
        } catch (const std::invalid_argument&) {
            continue;
        }
        std::cerr << "pi05 accepted a noise value outside the finite float32 range\n";
        return 1;
    }
    for (const double value : {-limit, -.25, 0., .25, limit}) {
        const auto result = parse(value);
        if (result.noise.size() != 1 || result.noise.front() != static_cast<float>(value)) {
            std::cerr << "pi05 changed a valid noise value\n";
            return 1;
        }
    }
    return 0;
}
