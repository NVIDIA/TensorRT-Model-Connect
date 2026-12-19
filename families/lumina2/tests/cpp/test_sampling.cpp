/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina2/runtime/sampling.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

} // namespace

int main() {
    using namespace trtmc::lumina2;
    const auto sigmas = flow_match_sigmas(4, 6.0);
    check(sigmas.size() == 5 && sigmas.front() == 1.0F && sigmas.back() == 0.0F, "sigma endpoints");
    check(std::abs(sigmas[1] - 18.0F / 19.0F) < 1e-7F && std::abs(sigmas[3] - 2.0F / 3.0F) < 1e-7F,
          "explicit inference sigmas must receive exactly one shift");
    std::vector<float> image{3.0F, 4.0F, -12.0F, -5.0F};
    guide(image, {1.0F, -2.0F, -6.0F, 3.0F}, 4.0F, 2);
    check(std::abs(std::hypot(image[0], image[1]) - 5.0F) < 1e-6F &&
              std::abs(std::hypot(image[2], image[3]) - 13.0F) < 1e-6F,
          "guidance must preserve each conditional row's norm");
    check(image[0] > 0.0F && image[1] > image[0] && image[2] < 0.0F && image[3] < 0.0F,
          "guidance direction");

    auto large = std::vector{1e30F, -1e30F};
    guide(large, {-1e30F, 1e30F}, 4.0F, 2);
    check(large[0] == 1e30F && large[1] == -1e30F, "FP32 squares overflow on large finite input");
    auto small = std::vector{1e-30F, -1e-30F};
    guide(small, {-1e-30F, 1e-30F}, 4.0F, 2);
    check(small[0] == 1e-30F && small[1] == -1e-30F, "FP32 squares underflow on tiny finite input");
    auto zero = std::vector{1.0F, -1.0F};
    guide(zero, {2.0F, -2.0F}, 2.0F, 2);
    check(zero[0] == 1.0F && zero[1] == -1.0F, "cancelled guidance row");

    auto latent = std::vector{1.0F, 2.0F};
    euler_step(latent, {1.0F, -2.0F}, 0.25F);
    check(latent[0] == 1.25F && latent[1] == 1.5F, "reverse flow Euler sign");
    bool rejected = false;
    try {
        euler_step(latent, {std::numeric_limits<float>::infinity(), 0.0F}, 0.25F);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "non-finite latent");
}
