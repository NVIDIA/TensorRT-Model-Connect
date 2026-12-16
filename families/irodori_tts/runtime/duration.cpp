/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/duration.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::irodori_tts {
namespace {

constexpr int kBracketOpen = 1;
constexpr int kBracketCloseFirst = 2;
constexpr int kBracketInsideAfter = 4;
constexpr int kBracketSelfClosed = 8;
constexpr double kDurationMaxLogRate = 3.0;

double softplus(double x) {
    if (x > 20.0)
        return x;
    if (x < -20.0)
        return std::exp(x);
    return std::log1p(std::exp(x));
}

} // namespace

DurationLayout build_duration_token_layout(const std::vector<std::int32_t>& text_ids,
                                           const std::vector<std::int8_t>& bracket_codes,
                                           const std::vector<std::int32_t>& scope_open_ids,
                                           const std::vector<std::int32_t>& scope_close_ids) {
    const std::size_t seq_len = text_ids.size();
    DurationLayout layout;
    layout.silent.assign(seq_len, false);
    layout.unit.assign(seq_len, -1);

    if (!bracket_codes.empty() && seq_len > 0) {
        std::vector<int> codes(seq_len, 0);
        std::vector<bool> has_bracket(seq_len, false);
        std::vector<bool> opens(seq_len, false);
        std::vector<bool> close_first(seq_len, false);
        std::vector<bool> inside_after(seq_len, false);
        std::vector<bool> self_closed(seq_len, false);

        for (std::size_t i = 0; i < seq_len; ++i) {
            const std::int32_t clamped = std::clamp<std::int32_t>(
                text_ids[i], 0, static_cast<std::int32_t>(bracket_codes.size() - 1));
            const int c = static_cast<int>(static_cast<unsigned char>(bracket_codes[clamped]));
            codes[i] = c;
            has_bracket[i] = (c != 0);
            opens[i] = (c & kBracketOpen) != 0;
            close_first[i] = (c & kBracketCloseFirst) != 0;
            inside_after[i] = (c & kBracketInsideAfter) != 0;
            self_closed[i] = (c & kBracketSelfClosed) != 0;
        }

        std::vector<bool> state_after(seq_len, false);
        std::int64_t last_bracket = -1;
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (has_bracket[i])
                last_bracket = static_cast<std::int64_t>(i);
            state_after[i] =
                (last_bracket >= 0) && inside_after[static_cast<std::size_t>(last_bracket)];
        }
        std::vector<bool> inside_before(seq_len, false);
        for (std::size_t i = 1; i < seq_len; ++i)
            inside_before[i] = state_after[i - 1];

        std::vector<std::size_t> first_at_or_after(seq_len, seq_len);
        std::size_t next_pos = seq_len;
        for (std::size_t i = seq_len; i-- > 0;) {
            if (has_bracket[i])
                next_pos = i;
            first_at_or_after[i] = next_pos;
        }

        std::vector<bool> closed_at_open(seq_len, false);
        for (std::size_t i = 0; i < seq_len; ++i) {
            const std::size_t next_b = (i + 1 < seq_len) ? first_at_or_after[i + 1] : seq_len;
            const bool next_closes = (next_b < seq_len) && close_first[next_b];
            closed_at_open[i] = opens[i] && (inside_after[i] ? next_closes : self_closed[i]);
        }

        std::int64_t last_open = -1;
        std::int32_t current_unit = -1;
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (opens[i])
                last_open = static_cast<std::int64_t>(i);
            const bool unit_closed =
                (last_open >= 0) && closed_at_open[static_cast<std::size_t>(last_open)];
            const bool member = (inside_before[i] || opens[i]) && unit_closed;
            if (member) {
                if (opens[i])
                    ++current_unit;
                layout.unit[i] = current_unit;
                layout.silent[i] = true;
            }
        }
    }

    if (scope_open_ids.size() != scope_close_ids.size() ||
        scope_open_ids.size() > kMaxScopePairsLimit) {
        throw std::invalid_argument("Irodori-TTS invalid scope_open_ids / scope_close_ids count");
    }
    const std::size_t num_pairs = scope_open_ids.size();
    layout.scope_source.assign(seq_len, std::vector<std::int32_t>(num_pairs, -1));
    for (std::size_t k = 0; k < num_pairs; ++k) {
        const std::int32_t open_id = scope_open_ids[k];
        const std::int32_t close_id = scope_close_ids[k];
        std::vector<std::int32_t> stack;
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (text_ids[i] == open_id) {
                layout.silent[i] = true;
                stack.push_back(static_cast<std::int32_t>(i));
            } else if (text_ids[i] == close_id) {
                layout.silent[i] = true;
                if (!stack.empty())
                    stack.pop_back();
            } else if (!stack.empty()) {
                layout.scope_source[i][k] = stack.back();
            }
        }
    }
    return layout;
}

double sum_duration_frames(const std::vector<float>& hidden, const std::vector<float>& token_logits,
                           const std::vector<float>& scope_alpha, const DurationLayout& layout,
                           const DurationUnitHead& unit_head, std::int64_t hidden_dim,
                           float norm_eps) {
    const std::size_t seq_len = token_logits.size();
    if (seq_len == 0 || hidden_dim <= 0)
        return 0.0;
    const auto hdim = static_cast<std::size_t>(hidden_dim);
    if (hidden.size() != seq_len * hdim || scope_alpha.size() != seq_len ||
        layout.silent.size() != seq_len || layout.unit.size() != seq_len ||
        layout.scope_source.size() != seq_len)
        throw std::runtime_error("Irodori-TTS duration predictor output size mismatch");
    for (float v : hidden) {
        if (!std::isfinite(v))
            throw std::runtime_error("Irodori-TTS non-finite duration predictor hidden state");
    }
    for (float v : token_logits) {
        if (!std::isfinite(v))
            throw std::runtime_error("Irodori-TTS non-finite duration predictor token logits");
    }
    for (float v : scope_alpha) {
        if (!std::isfinite(v))
            throw std::runtime_error("Irodori-TTS non-finite duration predictor scope alpha");
    }

    double total = 0.0;
    std::int32_t max_unit = -1;
    for (std::size_t i = 0; i < seq_len; ++i) {
        max_unit = std::max(max_unit, layout.unit[i]);
        if (layout.silent[i])
            continue;
        double frames = softplus(static_cast<double>(token_logits[i]));
        double log_rate = 0.0;
        for (std::int32_t src : layout.scope_source[i]) {
            if (src >= 0 && static_cast<std::size_t>(src) < seq_len)
                log_rate += static_cast<double>(scope_alpha[static_cast<std::size_t>(src)]);
        }
        log_rate = std::clamp(log_rate, -kDurationMaxLogRate, kDurationMaxLogRate);
        total += frames * std::exp(log_rate);
    }

    if (max_unit >= 0) {
        const std::size_t num_units = static_cast<std::size_t>(max_unit) + 1;
        std::vector<double> pooled(num_units * hdim, 0.0);
        std::vector<std::size_t> counts(num_units, 0);
        for (std::size_t i = 0; i < seq_len; ++i) {
            if (layout.unit[i] < 0)
                continue;
            const auto u = static_cast<std::size_t>(layout.unit[i]);
            ++counts[u];
            const float* row = hidden.data() + i * hdim;
            double* dst = pooled.data() + u * hdim;
            for (std::size_t d = 0; d < hdim; ++d)
                dst[d] += static_cast<double>(row[d]);
        }
        for (std::size_t u = 0; u < num_units; ++u) {
            if (counts[u] == 0)
                continue;
            const double inv_count = 1.0 / static_cast<double>(counts[u]);
            const double* row = pooled.data() + u * hdim;
            double mean_sq = 0.0;
            for (std::size_t d = 0; d < hdim; ++d) {
                const double m = row[d] * inv_count;
                mean_sq += m * m;
            }
            const double inv_rms = 1.0 / std::sqrt(mean_sq / static_cast<double>(hdim) +
                                                   static_cast<double>(norm_eps));
            double logit = static_cast<double>(unit_head.proj_bias);
            for (std::size_t d = 0; d < hdim; ++d) {
                const double m = row[d] * inv_count;
                const double normed = m * inv_rms * static_cast<double>(unit_head.norm_weight[d]);
                logit += normed * static_cast<double>(unit_head.proj_weight[d]);
            }
            if (!std::isfinite(logit))
                throw std::runtime_error("Irodori-TTS non-finite duration unit logit");
            total += softplus(logit);
        }
    }
    if (!std::isfinite(total))
        throw std::runtime_error("Irodori-TTS non-finite summed duration frames");
    return std::max(0.0, total);
}

std::int64_t find_flattening_point(const std::vector<float>& latent, std::int64_t num_frames,
                                   std::int64_t latent_dim, float target_value,
                                   std::int64_t window_size, float std_threshold,
                                   float mean_threshold) {
    if (num_frames <= 0 || latent_dim <= 0 || window_size <= 0)
        return num_frames;
    auto is_span_flat = [&](std::int64_t start, std::int64_t end) -> bool {
        double sum = 0.0;
        double sum_sq = 0.0;
        const std::int64_t obs_elems = (end - start) * latent_dim;
        for (std::int64_t f = start; f < end; ++f) {
            const float* row = latent.data() + static_cast<std::size_t>(f * latent_dim);
            for (std::int64_t d = 0; d < latent_dim; ++d) {
                const double v = static_cast<double>(row[d]);
                sum += v;
                sum_sq += v * v;
            }
        }
        const double mean = sum / static_cast<double>(obs_elems);
        const double var = std::max(0.0, sum_sq / static_cast<double>(obs_elems) - mean * mean);
        const double stdev = std::sqrt(var);
        return stdev < static_cast<double>(std_threshold) &&
               std::fabs(mean - static_cast<double>(target_value)) <
                   static_cast<double>(mean_threshold);
    };
    std::int64_t cutoff = num_frames;
    while (cutoff > 0 && is_span_flat(cutoff - 1, cutoff) &&
           is_span_flat(cutoff - 1, std::min(num_frames, cutoff - 1 + window_size)))
        --cutoff;
    return cutoff;
}

} // namespace trtmc::irodori_tts
