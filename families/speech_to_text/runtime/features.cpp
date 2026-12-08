/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "fbank.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace trtmc::speech_to_text {
namespace {

constexpr int kFft = 512;
constexpr int kBins = kFft / 2 + 1;
using Complex = std::complex<double>;
using Spectrum = std::array<Complex, kFft>;

double mel(double frequency) {
    return 1127.0 * std::log1p(frequency / 700.0);
}

struct FilterBank {
    std::array<double, kWindow> window{};
    std::array<Complex, kFft / 2> roots{};
    std::array<std::array<double, kBins>, kMelBins> weights{};

    FilterBank() {
        constexpr auto tau = 2 * std::numbers::pi;
        for (int i = 0; i < kWindow; ++i)
            window[i] = std::pow(0.5 - 0.5 * std::cos(tau * i / (kWindow - 1)), 0.85);
        for (int i = 0; i < kFft / 2; ++i)
            roots[i] = std::polar(1.0, -tau * i / kFft);
        const auto first = mel(20.0);
        const auto step = (mel(kSampleRate / 2.0) - first) / (kMelBins + 1);
        for (int bin = 0; bin < kBins; ++bin) {
            const auto location =
                (mel(static_cast<double>(bin) * kSampleRate / kFft) - first) / step;
            for (int band = 0; band < kMelBins; ++band)
                weights[band][bin] = std::max(0.0, 1.0 - std::abs(location - band - 1));
        }
    }
};

void transform(Spectrum& signal, const FilterBank& bank) {
    for (unsigned i = 1, reversed = 0; i < signal.size(); ++i) {
        unsigned bit = kFft / 2;
        while (reversed & bit) {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if (i < reversed)
            std::swap(signal[i], signal[reversed]);
    }
    for (int period = 2; period <= kFft; period *= 2) {
        const auto half = period / 2;
        for (int first = 0; first < kFft; first += period) {
            for (int i = 0; i < half; ++i) {
                const auto lower = signal[first + i];
                const auto upper = signal[first + i + half] * bank.roots[i * kFft / period];
                signal[first + i] = lower + upper;
                signal[first + i + half] = lower - upper;
            }
        }
    }
}

std::array<float, kMelBins> analyse(std::span<const float> frame, const FilterBank& bank) {
    const auto dc = std::accumulate(frame.begin(), frame.end(), 0.0) / kWindow;
    auto previous = static_cast<double>(frame.front()) - dc;
    Spectrum signal{};
    for (int i = 0; i < kWindow; ++i) {
        const auto sample = static_cast<double>(frame[i]) - dc;
        signal[i] = (sample - 0.97 * previous) * (32768.0 * bank.window[i]);
        previous = sample;
    }
    transform(signal, bank);
    std::array<double, kBins> power{};
    for (int i = 0; i < kBins; ++i)
        power[i] = std::norm(signal[i]);
    std::array<float, kMelBins> result{};
    for (int band = 0; band < kMelBins; ++band) {
        const auto& weights = bank.weights[band];
        const auto energy = std::inner_product(weights.begin(), weights.end(), power.begin(), 0.0);
        result[band] = static_cast<float>(
            std::log(std::max(energy, static_cast<double>(std::numeric_limits<float>::epsilon()))));
    }
    return result;
}

void normalize(float* begin, const int frames) {
    const auto end = begin + frames;
    const auto mean = std::accumulate(begin, end, 0.0) / frames;
    double squared = 0.0;
    for (auto sample = begin; sample != end; ++sample) {
        const auto centered = static_cast<double>(*sample) - mean;
        squared += centered * centered;
    }
    // A constant band (including silence) has no variance to normalize.
    if (squared == 0.0) {
        std::fill(begin, end, 0.0F);
        return;
    }
    const auto scale = std::sqrt(static_cast<double>(frames) / squared);
    for (auto sample = begin; sample != end; ++sample)
        *sample = static_cast<float>((static_cast<double>(*sample) - mean) * scale);
}

} // namespace

Features extract_features(std::span<const float> audio) {
    if (audio.size() < kWindow || audio.size() > kMaxSamples)
        throw std::invalid_argument("Speech2Text expects audio between 25 ms and 30 seconds");
    if (!std::all_of(audio.begin(), audio.end(), [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("Speech2Text expects finite PCM samples");
    static const FilterBank bank;
    const auto frames = 1 + static_cast<int>((audio.size() - kWindow) / kHop);
    Features output{frames, std::vector<float>(kMelBins * kMaxFrames, 0.0F)};
    for (int frame = 0; frame < frames; ++frame) {
        const auto bands = analyse(audio.subspan(frame * kHop, kWindow), bank);
        for (int band = 0; band < kMelBins; ++band)
            output.values[band * kMaxFrames + frame] = bands[band];
    }
    for (int band = 0; band < kMelBins; ++band)
        normalize(output.values.data() + band * kMaxFrames, frames);
    return output;
}

} // namespace trtmc::speech_to_text
