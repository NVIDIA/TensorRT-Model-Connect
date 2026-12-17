/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace trtmc::moss_image {
namespace {

constexpr int64_t kTrainTimesteps = 1000;
constexpr double kDefaultShift = 5.0;
constexpr double kTrainingShift = 1.0;
constexpr int64_t kFreqDim = 256;
constexpr int64_t kDitHeadDim = 128;
constexpr int64_t kDitRopeBands = kDitHeadDim / 8;
constexpr double kDitRopeBase = 10000.0;
constexpr int64_t kTextRotaryDim = 64;
constexpr int64_t kTextRotaryHalf = kTextRotaryDim / 2;
constexpr double kTextRopeTheta = 10000000.0;

std::vector<float> shifted_grid(int64_t count, double shift) {
    const double lower = shift / (static_cast<double>(kTrainTimesteps) + shift - 1.0);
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
        const float vf = i < halfway ? std::fmaf(step, static_cast<float>(i), start)
                                     : std::fmaf(-step, static_cast<float>(count - i - 1), end);
        out[static_cast<std::size_t>(i)] = (sf * vf) / (1.0F + (sf - 1.0F) * vf);
    }
    return out;
}

} // namespace

std::vector<float> sigma_schedule(int64_t steps) {
    if (steps < 1 || steps > kTrainTimesteps)
        throw std::invalid_argument("MOSS-Image num_steps must be between 1 and 1000");

    const auto sigmas = shifted_grid(steps, kDefaultShift);
    auto training = shifted_grid(kTrainTimesteps, kTrainingShift);
    std::reverse(training.begin(), training.end());

    std::vector<float> snapped;
    snapped.reserve(static_cast<std::size_t>(steps) + 1);
    for (const float sigma : sigmas) {
        const auto it = std::lower_bound(training.begin(), training.end(), sigma);
        const std::size_t upper = it == training.end()
                                      ? training.size() - 1
                                      : static_cast<std::size_t>(it - training.begin());
        const std::size_t lower = upper > 0 ? upper - 1 : 0;
        const float dist_lo = std::fabs(sigma - training[lower]);
        const float dist_hi = std::fabs(training[upper] - sigma);
        const float chosen = dist_lo <= dist_hi ? training[lower] : training[upper];
        if (snapped.empty() || snapped.back() != chosen)
            snapped.push_back(chosen);
    }
    snapped.push_back(0.0F);
    return snapped;
}

std::vector<float> time_sinusoid(float timestep) {
    constexpr int64_t half = kFreqDim / 2;
    std::vector<float> out(static_cast<std::size_t>(kFreqDim));
    const double t = static_cast<double>(timestep);
    for (int64_t i = 0; i < half; ++i) {
        const double freq = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double phase = t * freq;
        out[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(phase));
        out[static_cast<std::size_t>(half + i)] = static_cast<float>(std::sin(phase));
    }
    return out;
}

std::vector<float> build_dit_rope(int64_t height, int64_t width, int64_t text_length) {
    if (height < 1 || width < 1 || text_length < 1)
        throw std::invalid_argument("MOSS-Image RoPE requires positive height, width, text_length");
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    if (height > max_i64 / width)
        throw std::overflow_error("MOSS-Image RoPE spatial dimensions overflow");
    const int64_t image_tokens = height * width;
    if (image_tokens > max_i64 - text_length)
        throw std::overflow_error("MOSS-Image RoPE token count overflow");
    const int64_t total_tokens = image_tokens + text_length;
    if (total_tokens > max_i64 / kDitHeadDim ||
        static_cast<uint64_t>(total_tokens) >
            std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(kDitHeadDim))
        throw std::overflow_error("MOSS-Image RoPE buffer size overflow");

    float bands[kDitRopeBands];
    for (int64_t b = 0; b < kDitRopeBands; ++b) {
        const float exponent = static_cast<float>(b) / static_cast<float>(kDitRopeBands);
        bands[b] = static_cast<float>(1.0 / std::pow(kDitRopeBase, static_cast<double>(exponent)));
    }

    std::vector<float> out(static_cast<std::size_t>(total_tokens) *
                           static_cast<std::size_t>(kDitHeadDim));

    const float h_center = 0.5F * static_cast<float>(height - 1);
    const float w_center = 0.5F * static_cast<float>(width - 1);
    const float f_image = static_cast<float>(text_length);

    auto write_token = [&](int64_t token_index, float c0, float c1, float c2, float c3) {
        const float coords[4] = {c0, c1, c2, c3};
        float* dst = out.data() + static_cast<std::size_t>(token_index * kDitHeadDim);
        for (int64_t axis = 0; axis < 4; ++axis) {
            for (int64_t b = 0; b < kDitRopeBands; ++b) {
                const float phase = coords[axis] * bands[b];
                const std::size_t offset = static_cast<std::size_t>(axis * kDitRopeBands + b);
                dst[offset] = std::sin(phase);
                dst[64 + offset] = std::cos(phase);
            }
        }
    };

    int64_t idx = 0;
    for (int64_t row = 0; row < height; ++row) {
        const float h_coord = static_cast<float>(row) - h_center;
        for (int64_t col = 0; col < width; ++col) {
            const float w_coord = static_cast<float>(col) - w_center;
            write_token(idx++, 0.0F, f_image, h_coord, w_coord);
        }
    }
    for (int64_t pos = 0; pos < text_length; ++pos)
        write_token(idx++, 0.0F, static_cast<float>(pos), 0.0F, 0.0F);
    return out;
}

void build_text_rope(int64_t start_pos, int64_t count, std::vector<float>& cos_half,
                     std::vector<float>& sin_half) {
    if (start_pos < 0 || count < 1)
        throw std::invalid_argument(
            "MOSS-Image text RoPE requires non-negative start and count>=1");
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    if (start_pos > max_i64 - (count - 1) || count > max_i64 / kTextRotaryHalf ||
        static_cast<uint64_t>(count) >
            std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(kTextRotaryHalf))
        throw std::overflow_error("MOSS-Image text RoPE dimensions overflow");
    double inv_freq[kTextRotaryHalf];
    for (int64_t j = 0; j < kTextRotaryHalf; ++j) {
        inv_freq[j] = 1.0 / std::pow(kTextRopeTheta, static_cast<double>(2 * j) /
                                                         static_cast<double>(kTextRotaryDim));
    }
    const std::size_t total_elems =
        static_cast<std::size_t>(count) * static_cast<std::size_t>(kTextRotaryHalf);
    cos_half.resize(total_elems);
    sin_half.resize(total_elems);
    for (int64_t i = 0; i < count; ++i) {
        const double pos = static_cast<double>(start_pos + i);
        for (int64_t j = 0; j < kTextRotaryHalf; ++j) {
            const double angle = pos * inv_freq[j];
            const std::size_t offset = static_cast<std::size_t>(i * kTextRotaryHalf + j);
            cos_half[offset] = static_cast<float>(std::cos(angle));
            sin_half[offset] = static_cast<float>(std::sin(angle));
        }
    }
}

float guided_velocity(float positive, float negative, float scale) {
    return negative + scale * (positive - negative);
}

float next_latent(float latent, float velocity, float sigma, float next_sigma) {
    return latent + (next_sigma - sigma) * velocity;
}

} // namespace trtmc::moss_image
