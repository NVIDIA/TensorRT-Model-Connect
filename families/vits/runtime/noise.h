/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace trtmc::vits {

// Seeded CPU float-normal stream used by the declared upstream reference.
// Short requests retain a double Box-Muller spare. Contiguous requests of at
// least sixteen values transform blocks of eight pairs and redraw the tail.
class Noise {
  public:
    explicit Noise(std::uint64_t seed) : engine_(static_cast<std::uint32_t>(seed)) {}

    std::vector<float> normal(std::size_t count) {
        std::vector<float> result(count);
        if (count < 16) {
            for (auto& value : result)
                value = scalar();
            return result;
        }
        for (auto& value : result)
            value = uniform_float();
        for (std::size_t offset = 0; offset + 16 <= count; offset += 16)
            transform(result.data() + offset);
        if (count % 16) {
            auto* tail = result.data() + count - 16;
            for (std::size_t i = 0; i < 16; ++i)
                tail[i] = uniform_float();
            transform(tail);
        }
        return result;
    }

    std::vector<float> transposed_normal(std::size_t channels, std::size_t frames) {
        if (channels == 0 || frames == 0)
            return {};
        if (frames > std::numeric_limits<std::size_t>::max() / channels)
            throw std::length_error("vits transposed noise sample count overflows");
        const auto count = channels * frames;
        if (channels == 1 || frames == 1)
            return normal(count);
        // randn_like preserves the expanded prior's transposed (frame, channel)
        // storage. The CPU noncontiguous path uses scalar double normal pairs.
        std::vector<float> result(count);
        for (std::size_t frame = 0; frame < frames; ++frame)
            for (std::size_t channel = 0; channel < channels; ++channel)
                result[channel * frames + frame] = scalar();
        return result;
    }

  private:
    float uniform_float() {
        return static_cast<float>(engine_() & 0xffffffU) * (1.0F / 16777216.0F);
    }
    double uniform_double() {
        const std::uint64_t high = engine_(), low = engine_();
        return static_cast<double>(((high << 32) | low) & 0x1fffffffffffffULL) *
               (1.0 / 9007199254740992.0);
    }
    float scalar() {
        if (spare_) {
            const auto value = *spare_;
            spare_.reset();
            return static_cast<float>(value);
        }
        const auto angle_uniform = uniform_double(), radius_uniform = uniform_double();
        const double radius = std::sqrt(-2.0 * std::log1p(-radius_uniform));
        const double theta = 6.2831853071795864769 * angle_uniform;
        spare_ = radius * std::sin(theta);
        return static_cast<float>(radius * std::cos(theta));
    }
    static void transform(float* values) {
        for (std::size_t i = 0; i < 8; ++i) {
            const float radius = std::sqrt(-2.0F * std::log(1.0F - values[i]));
            const float theta = 6.2831853071795864769F * values[i + 8];
            values[i] = radius * std::cos(theta);
            values[i + 8] = radius * std::sin(theta);
        }
    }
    std::mt19937 engine_;
    std::optional<double> spare_;
};
} // namespace trtmc::vits
