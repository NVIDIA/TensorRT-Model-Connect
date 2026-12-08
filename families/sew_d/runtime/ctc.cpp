/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sew_d/runtime/ctc.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace trtmc::sew_d {

namespace {
// The reference divides by sqrt(var + 1e-7); the epsilon is inside the root.
constexpr double kNormalizeEpsilon = 1e-7;
} // namespace

std::vector<float> mix_mono(const float* samples, std::int64_t count, std::int32_t channels) {
    if (samples == nullptr || count <= 0)
        throw std::invalid_argument("sew_d requires float32 PCM input");
    if (channels <= 0)
        throw std::invalid_argument("sew_d requires at least one audio channel");
    if (count % channels != 0)
        throw std::invalid_argument("sew_d input is not a whole number of audio frames");

    const std::int64_t frames = count / channels;
    std::vector<float> mono(static_cast<std::size_t>(frames));
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        double total = 0.0;
        for (std::int32_t channel = 0; channel < channels; ++channel) {
            const auto value = samples[frame * channels + channel];
            if (!std::isfinite(value))
                throw std::invalid_argument("SEW-D audio contains a non-finite sample");
            total += value;
        }
        mono[static_cast<std::size_t>(frame)] = static_cast<float>(total / channels);
    }
    return mono;
}

void normalize_waveform(std::vector<float>& samples) {
    if (samples.empty())
        throw std::invalid_argument("sew_d cannot normalise an empty clip");

    double total = 0.0;
    for (const auto value : samples)
        total += static_cast<double>(value);
    const double mean = total / static_cast<double>(samples.size());

    double squared = 0.0;
    for (const auto value : samples) {
        const double centred = static_cast<double>(value) - mean;
        squared += centred * centred;
    }
    const double variance = squared / static_cast<double>(samples.size());
    const auto deviation = std::sqrt(variance + static_cast<double>(kNormalizeEpsilon));
    for (auto& value : samples)
        value = static_cast<float>((static_cast<double>(value) - mean) / deviation);
}

std::int64_t feature_frames(std::int64_t samples, const std::vector<std::int32_t>& kernels,
                            const std::vector<std::int32_t>& strides) {
    if (kernels.size() != strides.size() || kernels.empty())
        throw std::invalid_argument("sew_d needs one kernel and stride per encoder layer");
    std::int64_t length = samples;
    for (std::size_t layer = 0; layer < kernels.size(); ++layer) {
        const auto kernel = static_cast<std::int64_t>(kernels[layer]);
        const auto stride = static_cast<std::int64_t>(strides[layer]);
        if (kernel <= 0 || stride <= 0)
            throw std::invalid_argument("sew_d encoder geometry is not positive");
        if (length < kernel)
            return 0;
        length = (length - kernel) / stride + 1;
    }
    return length;
}

CtcDecoded greedy_decode(const float* logits, std::int64_t frames, std::int64_t vocab_size,
                         const CtcVocabulary& vocabulary) {
    if (logits == nullptr || frames <= 0 || vocab_size <= 0)
        throw std::invalid_argument("sew_d cannot decode an empty logit block");
    if (static_cast<std::int64_t>(vocabulary.tokens.size()) != vocab_size)
        throw std::invalid_argument("sew_d vocabulary does not match the logit width");

    CtcDecoded decoded;
    std::int32_t previous = -1;
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        const float* row = logits + frame * vocab_size;
        std::int64_t best = 0;
        for (std::int64_t index = 0; index < vocab_size; ++index) {
            if (!std::isfinite(row[index]))
                throw std::runtime_error("SEW-D engine returned a non-finite logit");
            if (row[index] > row[best])
                best = index;
        }

        const auto token_id = static_cast<std::int32_t>(best);
        // Collapse first, then drop the blank. A blank between two identical
        // frames is exactly what keeps a doubled letter from being collapsed.
        if (token_id == previous)
            continue;
        previous = token_id;
        if (token_id == vocabulary.blank_token_id)
            continue;
        decoded.token_ids.push_back(token_id);
        const auto& token = vocabulary.tokens[static_cast<std::size_t>(token_id)];
        decoded.text += (token == vocabulary.word_delimiter_token) ? std::string(" ") : token;
    }
    const auto first = decoded.text.find_first_not_of(" ");
    if (first == std::string::npos)
        decoded.text.clear();
    else
        decoded.text = decoded.text.substr(first, decoded.text.find_last_not_of(" ") - first + 1);
    return decoded;
}

} // namespace trtmc::sew_d
