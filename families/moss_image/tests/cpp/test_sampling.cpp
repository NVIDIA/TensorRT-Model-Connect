/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool close_to(float actual, float expected, float tol) {
    return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

std::vector<float> ref_float32_grid(int64_t count, double shift) {
    const double lower = shift / (1000.0 + shift - 1.0);
    const float start = 1.0F;
    const float end = static_cast<float>(lower);
    const float sf = static_cast<float>(shift);
    std::vector<float> out(static_cast<std::size_t>(count));
    if (count == 1) {
        out[0] = (sf * start) / (1.0F + (sf - 1.0F) * start);
        return out;
    }
    const float step = (end - start) / static_cast<float>(count - 1);
    const int64_t halfway = count / 2;
    for (int64_t i = 0; i < count; ++i) {
        const float vf = i < halfway ? start + step * static_cast<float>(i)
                                     : end - step * static_cast<float>(count - i - 1);
        out[static_cast<std::size_t>(i)] = (sf * vf) / (1.0F + (sf - 1.0F) * vf);
    }
    return out;
}

std::vector<std::size_t> ref_training_indices(int64_t steps, const std::vector<float>& training) {
    const auto sigmas = ref_float32_grid(steps, 5.0);
    std::vector<std::size_t> indices;
    for (const float sigma : sigmas) {
        const auto it = std::lower_bound(training.begin(), training.end(), sigma);
        const std::size_t upper = it == training.end()
                                      ? training.size() - 1
                                      : static_cast<std::size_t>(it - training.begin());
        const std::size_t lower = upper > 0 ? upper - 1 : 0;
        const std::size_t chosen =
            std::fabs(sigma - training[lower]) <= std::fabs(training[upper] - sigma) ? lower
                                                                                     : upper;
        if (indices.empty() || training[indices.back()] != training[chosen])
            indices.push_back(chosen);
    }
    return indices;
}

} // namespace

int main() {
    using namespace trtmc::moss_image;

    const auto one = sigma_schedule(1);
    if (one.size() != 2 || !close_to(one[0], 1.0F, 1e-6F) || one[1] != 0.0F)
        throw std::runtime_error("1-step MOSS-Image sigma schedule mismatch");

    const auto fifty = sigma_schedule(50);
    const std::vector<float> expected_50 = {
        1.000F, 0.996F, 0.992F, 0.987F, 0.983F, 0.978F, 0.973F, 0.968F, 0.963F, 0.957F, 0.952F,
        0.946F, 0.939F, 0.933F, 0.926F, 0.919F, 0.912F, 0.905F, 0.897F, 0.888F, 0.880F, 0.871F,
        0.861F, 0.851F, 0.840F, 0.829F, 0.817F, 0.805F, 0.791F, 0.777F, 0.762F, 0.746F, 0.729F,
        0.711F, 0.692F, 0.671F, 0.648F, 0.623F, 0.597F, 0.568F, 0.536F, 0.501F, 0.463F, 0.421F,
        0.373F, 0.321F, 0.261F, 0.193F, 0.115F, 0.024F, 0.000F};
    if (fifty.size() != expected_50.size())
        throw std::runtime_error("50-step MOSS-Image sigma schedule length mismatch");
    for (std::size_t i = 0; i < expected_50.size(); ++i) {
        if (!close_to(fifty[i], expected_50[i], 1e-6F))
            throw std::runtime_error("50-step MOSS-Image snapped sigma mismatch");
    }

    const auto thousand = sigma_schedule(1000);
    if (thousand.size() != 616 || thousand.front() != 1.0F || thousand.back() != 0.0F)
        throw std::runtime_error("1000-step MOSS-Image deduplicated schedule size mismatch");
    const std::vector<float> expected_1000_head = {1.000F, 0.999F, 0.998F, 0.997F,
                                                   0.996F, 0.995F, 0.994F, 0.993F};
    for (std::size_t i = 0; i < expected_1000_head.size(); ++i) {
        if (!close_to(thousand[i], expected_1000_head[i], 1e-6F))
            throw std::runtime_error("1000-step MOSS-Image schedule head mismatch");
    }
    const std::vector<float> expected_1000_tail = {0.043F, 0.039F, 0.034F, 0.029F, 0.024F, 0.000F};
    for (std::size_t i = 0; i < expected_1000_tail.size(); ++i) {
        const std::size_t pos = thousand.size() - expected_1000_tail.size() + i;
        if (!close_to(thousand[pos], expected_1000_tail[i], 1e-6F))
            throw std::runtime_error("1000-step MOSS-Image schedule tail mismatch");
    }
    for (std::size_t i = 1; i < thousand.size(); ++i) {
        if (!(thousand[i] < thousand[i - 1]))
            throw std::runtime_error("1000-step MOSS-Image sigmas must strictly decrease");
    }

    // Exhaustive training-index parity across every supported step count 1..1000
    // plus hardcoded PyTorch float32 linspace fixtures (independent of compiler FMA).
    auto training = ref_float32_grid(1000, 1.0);
    std::reverse(training.begin(), training.end());
    const auto index_checksum = [&](const std::vector<float>& schedule) -> uint64_t {
        uint64_t chk = 0;
        for (std::size_t i = 0; i + 1 < schedule.size(); ++i) {
            const auto it = std::lower_bound(training.begin(), training.end(), schedule[i]);
            if (it == training.end() || *it != schedule[i])
                throw std::runtime_error("sigma_schedule entry is not a training grid sigma");
            const uint64_t idx = static_cast<uint64_t>(it - training.begin());
            chk = chk * 1315423911ULL + idx + static_cast<uint64_t>(i) + 1ULL;
        }
        return chk;
    };
    struct ScheduleFixture {
        int64_t steps;
        std::size_t expected_active;
        uint64_t expected_checksum;
    };
    const ScheduleFixture fixtures[] = {
        {1, 1, 0x00000000000003e8ULL},      {20, 20, 0xac120bf471bc9121ULL},
        {50, 50, 0x71bf3d39f2c0db28ULL},    {822, 556, 0x2d238ff9ae932bafULL},
        {984, 610, 0x05dcb8bbac5c2c42ULL},  {997, 614, 0xad7fe65170600f47ULL},
        {1000, 615, 0xc5c3a0c12a82da56ULL},
    };
    for (const auto& fx : fixtures) {
        const auto actual = sigma_schedule(fx.steps);
        if (actual.size() != fx.expected_active + 1 || actual.back() != 0.0F ||
            index_checksum(actual) != fx.expected_checksum)
            throw std::runtime_error("sigma_schedule PyTorch fixture mismatch for step count " +
                                     std::to_string(fx.steps));
    }
    for (int64_t steps = 1; steps <= 1000; ++steps) {
        const auto actual = sigma_schedule(steps);
        const auto expected_indices = ref_training_indices(steps, training);
        if (actual.size() != expected_indices.size() + 1 || actual.back() != 0.0F)
            throw std::runtime_error("sigma_schedule length mismatch for step count " +
                                     std::to_string(steps));
        for (std::size_t i = 0; i < expected_indices.size(); ++i) {
            if (actual[i] != training[expected_indices[i]])
                throw std::runtime_error("sigma_schedule training index mismatch for step count " +
                                         std::to_string(steps));
        }
    }

    const auto sinu = time_sinusoid(1000.0F);
    if (sinu.size() != 256)
        throw std::runtime_error("time_sinusoid must produce 256 floats");
    if (!close_to(sinu[0], static_cast<float>(std::cos(1000.0)), 1e-6F) ||
        !close_to(sinu[128], static_cast<float>(std::sin(1000.0)), 1e-6F))
        throw std::runtime_error("time_sinusoid frequency 0 mismatch");

    const auto rope = build_dit_rope(2, 2, 3);
    if (rope.size() != (4 + 3) * 128)
        throw std::runtime_error("build_dit_rope size mismatch");
    // Text token 0 has coords (0, 0, 0, 0) -> sin=0, cos=1 everywhere.
    const std::size_t text0 = 4 * 128;
    for (std::size_t i = 0; i < 64; ++i) {
        if (rope[text0 + i] != 0.0F || rope[text0 + 64 + i] != 1.0F)
            throw std::runtime_error("build_dit_rope text token 0 must be identity");
    }

    std::vector<float> cos_half, sin_half;
    build_text_rope(0, 4, cos_half, sin_half);
    if (cos_half.size() != 4 * 32 || sin_half.size() != 4 * 32)
        throw std::runtime_error("build_text_rope size mismatch");
    for (std::size_t j = 0; j < 32; ++j) {
        if (cos_half[j] != 1.0F || sin_half[j] != 0.0F)
            throw std::runtime_error("build_text_rope pos 0 must be identity");
    }

    if (!close_to(guided_velocity(2.0F, 1.0F, 3.0F), 4.0F, 1e-6F))
        throw std::runtime_error("CFG formula mismatch");
    if (!close_to(next_latent(1.0F, 2.0F, 0.8F, 0.6F), 0.6F, 1e-6F))
        throw std::runtime_error("Euler update mismatch");
}
