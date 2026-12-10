/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace trtmc::helios {
inline constexpr int kFrames = 33;
inline constexpr int kChannels = 16;
inline constexpr int kLatentFrames = 9;
inline constexpr double kFps = 24.0;

struct Guidance {
    explicit Guidance(double scale)
        : enabled(scale > 1.0), coefficient(static_cast<float>(scale)) {}
    bool enabled;
    float coefficient;
};

inline std::vector<double> future_timestamps(std::optional<double> last) {
    const double start = last ? *last + 1.0 / kFps : 0.0;
    double previous = last.value_or(-1.0);
    std::vector<double> times;
    times.reserve(kFrames);
    for (int frame = 0; frame < kFrames; ++frame) {
        const double current = start + static_cast<double>(frame) / kFps;
        if (!std::isfinite(current) || !(current > previous))
            throw std::invalid_argument("Helios cannot advance the source clock");
        times.push_back(current);
        previous = current;
    }
    return times;
}

class Random {
  public:
    explicit Random(std::uint32_t seed) : engine_(seed) {}

    double uniform() { return (static_cast<double>(engine_()) + 0.5) / 4294967296.0; }

    std::vector<float> normal(std::size_t count) {
        std::vector<float> values(count);
        for (std::size_t i = 0; i < count; i += 2) {
            const double radius = std::sqrt(-2.0 * std::log(uniform()));
            constexpr double turn = 6.28318530717958647692;
            const double angle = turn * uniform();
            values[i] = static_cast<float>(radius * std::cos(angle));
            if (i + 1 < count)
                values[i + 1] = static_cast<float>(radius * std::sin(angle));
        }
        return values;
    }

  private:
    std::mt19937 engine_;
};

struct History {
    std::vector<float> short_term, mid_term, long_term;
};

inline History pack_history(const std::vector<float>& anchor, const std::vector<float>& source,
                            std::size_t plane) {
    const std::size_t one_frame = kChannels * plane;
    if (anchor.size() != one_frame || source.size() != kLatentFrames * one_frame)
        throw std::invalid_argument("Invalid Helios anchor or history latent shape");
    History packed{
        std::vector<float>(2 * one_frame),
        std::vector<float>(2 * one_frame),
        std::vector<float>(16 * one_frame),
    };
    // The reference left pads 9 source latents to 19. The first video frame is
    // encoded independently as a persistent anchor for the short history.
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
        const auto* clip = source.data() + channel * kLatentFrames * plane;
        auto* short_frames = packed.short_term.data() + channel * 2 * plane;
        std::copy_n(anchor.data() + channel * plane, plane, short_frames);
        std::copy_n(clip + 8 * plane, plane, short_frames + plane);
        std::copy_n(clip + 6 * plane, 2 * plane, packed.mid_term.data() + channel * 2 * plane);
        std::copy_n(clip, 6 * plane, packed.long_term.data() + (channel * 16 + 10) * plane);
    }
    return packed;
}
} // namespace trtmc::helios
