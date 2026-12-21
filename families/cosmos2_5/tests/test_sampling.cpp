/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sampling.h"

#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::cosmos2_5::sample_velocity;
    const auto result = sample_velocity({0.75F, -0.25F}, 4, [](auto latent, float) {
        return std::vector<float>{0.125F + 0.2F * latent[0], 0.125F + 0.2F * latent[1]};
    });
    if (std::abs(result.at(0) - 0.501321499F) > 2e-6F) {
        throw std::runtime_error("Sampler does not match the UniPC reference");
    }

    const auto identity = sample_velocity({1.0F, 2.0F}, 1, [](auto latent, float) {
        return std::vector<float>(latent.size(), 0.0F);
    });
    if (identity != std::vector<float>{1.0F, 2.0F}) {
        throw std::runtime_error("Zero velocity must preserve a one-step sample");
    }

    try {
        sample_velocity({1.0F, 2.0F}, 1, [](auto, float) { return std::vector<float>{0.0F}; });
        throw std::logic_error("Sampler accepted the wrong velocity shape");
    } catch (const std::runtime_error&) {
    }
    try {
        sample_velocity({1.0F}, 1, [](auto, float) {
            return std::vector<float>{std::numeric_limits<float>::infinity()};
        });
        throw std::logic_error("Sampler accepted a non-finite velocity");
    } catch (const std::runtime_error&) {
    }
}
