/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/scheduler.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace k = trtmc::kandinsky;

namespace {
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("Kandinsky scheduler check failed");
}
} // namespace

int main() {
    check(k::prior_timesteps(5) == std::vector<int>{999, 749, 500, 250, 0});
    check(k::decoder_timesteps(5) == std::vector<int>{801, 601, 401, 201, 1});
    check(k::prior_step(3.0F, 16.0F, 0.0F, 0.97, 1.0) == 10.0F);
    const auto extreme = std::numeric_limits<float>::max();
    check(k::guided_prediction(-extreme, extreme, 0.75F) == extreme / 2.0F);
    check(std::abs(k::decoder_step(2.0F, 0.0F, 0.25, 1.0) - 4.0F) < 1e-6F);
    k::Noise noise(42);
    check(std::abs(noise.next() - 0.41471976F) < 1e-6F);
}
