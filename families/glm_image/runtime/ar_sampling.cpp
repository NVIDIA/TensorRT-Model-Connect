/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from transformers GlmImageModel / GlmImageProcessor; see NOTICE.
#include "families/glm_image/runtime/ar_sampling.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace trtmc::glm_image {
namespace {

std::vector<double> compute_inv_freq(const ArRuntimeConfig& ar) {
    const std::int32_t half = ar.rotary_dim / 2;
    std::vector<double> inv_freq(static_cast<std::size_t>(half));
    const double theta = static_cast<double>(ar.rope_theta);
    const double dim = static_cast<double>(ar.rotary_dim);
    for (std::int32_t i = 0; i < half; ++i) {
        const double exponent = static_cast<double>(2 * i) / dim;
        inv_freq[static_cast<std::size_t>(i)] = 1.0 / std::pow(theta, exponent);
    }
    return inv_freq;
}

void write_mrope_row(const std::array<std::int32_t, 3>& pos, const ArRuntimeConfig& ar,
                     const std::vector<double>& inv_freq, float* cos_out, float* sin_out) {
    std::int32_t offset = 0;
    for (std::size_t sec = 0; sec < 3; ++sec) {
        const std::int32_t count = ar.mrope_section[sec];
        const double p = static_cast<double>(pos[sec]);
        for (std::int32_t j = 0; j < count; ++j) {
            const std::size_t idx = static_cast<std::size_t>(offset + j);
            const double angle = p * inv_freq[idx];
            cos_out[idx] = static_cast<float>(std::cos(angle));
            sin_out[idx] = static_cast<float>(std::sin(angle));
        }
        offset += count;
    }
}

} // namespace

std::string format_ar_t2i_prompt(std::string_view prompt, const RuntimeConfig& config) {
    std::string out;
    out.reserve(prompt.size() + 64);
    out.append(prompt);
    out.append(config.ar.grid_bos_token);
    out.append(std::to_string(config.token_h));
    out.push_back(' ');
    out.append(std::to_string(config.token_w));
    out.append(config.ar.grid_eos_token);
    out.append(config.ar.grid_bos_token);
    out.append(std::to_string(config.prev_token_h));
    out.push_back(' ');
    out.append(std::to_string(config.prev_token_w));
    out.append(config.ar.grid_eos_token);
    out.append(config.ar.bos_token);
    return out;
}

RotaryTable build_ar_prefill_rope(std::int32_t seq_len, const ArRuntimeConfig& ar) {
    if (seq_len <= 0)
        throw std::invalid_argument("glm_image prefill seq_len must be positive");
    const std::size_t half = static_cast<std::size_t>(ar.rotary_dim / 2);
    const auto inv_freq = compute_inv_freq(ar);
    RotaryTable table;
    table.cos.resize(static_cast<std::size_t>(seq_len) * half);
    table.sin.resize(static_cast<std::size_t>(seq_len) * half);
    for (std::int32_t p = 0; p < seq_len; ++p) {
        const std::size_t base = static_cast<std::size_t>(p) * half;
        write_mrope_row({p, p, p}, ar, inv_freq, table.cos.data() + base, table.sin.data() + base);
    }
    return table;
}

std::vector<std::array<std::int32_t, 3>> build_ar_decode_positions(std::int32_t prefill_len,
                                                                   const RuntimeConfig& config) {
    if (prefill_len <= 0)
        throw std::invalid_argument("glm_image prefill_len must be positive");
    std::vector<std::array<std::int32_t, 3>> positions;
    positions.reserve(static_cast<std::size_t>(config.ar_max_new_tokens()));

    std::int32_t decode_pos = prefill_len;
    // Matches GlmImageModel.get_rope_index: reverse order of target grids -> preview first, then
    // target.
    const std::array<std::pair<std::int32_t, std::int32_t>, 2> grids = {{
        {config.prev_token_h, config.prev_token_w},
        {config.token_h, config.token_w},
    }};
    for (const auto& [gh, gw] : grids) {
        for (std::int32_t r = 0; r < gh; ++r) {
            for (std::int32_t c = 0; c < gw; ++c)
                positions.push_back({decode_pos, decode_pos + r, decode_pos + c});
        }
        decode_pos += std::max(gh, gw);
    }
    // Terminal end marker position.
    positions.push_back({decode_pos, decode_pos, decode_pos});
    return positions;
}

RotaryTable build_ar_step_rope(const std::array<std::int32_t, 3>& pos, const ArRuntimeConfig& ar) {
    const std::size_t half = static_cast<std::size_t>(ar.rotary_dim / 2);
    const auto inv_freq = compute_inv_freq(ar);
    RotaryTable table;
    table.cos.resize(half);
    table.sin.resize(half);
    write_mrope_row(pos, ar, inv_freq, table.cos.data(), table.sin.data());
    return table;
}

std::int32_t sample_ar_token(const float* logits, std::int32_t vocab_size, bool do_sample,
                             double temperature, double top_p, std::int32_t top_k,
                             SplitMix64& rng) {
    if (logits == nullptr || vocab_size <= 0)
        throw std::invalid_argument("glm_image invalid AR logits buffer");
    if (!std::isfinite(temperature) || temperature < 0.0)
        throw std::invalid_argument("glm_image AR temperature must be finite and >= 0");
    if (!std::isfinite(top_p) || !(top_p > 0.0 && top_p <= 1.0))
        throw std::invalid_argument("glm_image AR top_p must be in (0, 1]");
    if (top_k < 0)
        throw std::invalid_argument("glm_image AR top_k must be >= 0");

    // Validate finiteness and find argmax (also needed for greedy and softmax stability).
    std::int32_t best_id = 0;
    double max_logit = static_cast<double>(logits[0]);
    if (!std::isfinite(max_logit))
        throw std::runtime_error("glm_image AR engine produced non-finite logits");
    for (std::int32_t i = 1; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v))
            throw std::runtime_error("glm_image AR engine produced non-finite logits");
        if (v > max_logit) {
            max_logit = v;
            best_id = i;
        }
    }

    if (!do_sample || temperature == 0.0)
        return best_id;

    // Effective top-k matching HF TopKLogitsWarper: keep every candidate >= the kth-largest logit
    // (preserving all ties at the cutoff rather than arbitrarily truncating to k entries).
    const std::int32_t k = (top_k == 0 || top_k >= vocab_size) ? vocab_size : top_k;
    std::vector<std::int32_t> order(static_cast<std::size_t>(vocab_size));
    std::iota(order.begin(), order.end(), 0);
    auto cmp = [&](std::int32_t a, std::int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    if (k < vocab_size) {
        std::nth_element(order.begin(), order.begin() + (k - 1), order.end(), cmp);
        const float cutoff = logits[order[static_cast<std::size_t>(k - 1)]];
        auto new_end = std::remove_if(order.begin(), order.end(),
                                      [&](std::int32_t id) { return logits[id] < cutoff; });
        order.erase(new_end, order.end());
    }
    std::sort(order.begin(), order.end(), cmp);

    // Compute normalized probabilities in FP64 on the top-k candidates.
    // Subtract max before dividing by temperature so tiny positive temperatures cannot
    // overflow 1/temperature into inf * 0 = NaN on tied maximum logits.
    std::vector<double> probs(order.size());
    const double top_logit = static_cast<double>(logits[order[0]]);
    double sum = 0.0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const double diff = static_cast<double>(logits[order[i]]) - top_logit;
        const double p = (diff == 0.0) ? 1.0 : std::exp(diff / temperature);
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum))
        return best_id;
    for (double& p : probs)
        p /= sum;

    // Nucleus (top-p) truncation keeping at least 1 token (matches HF TopPLogitsWarper).
    std::size_t kept = probs.size();
    if (top_p < 1.0) {
        double cum = 0.0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                kept = i + 1;
                break;
            }
        }
    }
    double kept_sum = 0.0;
    for (std::size_t i = 0; i < kept; ++i)
        kept_sum += probs[i];

    const double draw = rng.next_open_unit() * kept_sum;
    double acc = 0.0;
    for (std::size_t i = 0; i < kept; ++i) {
        acc += probs[i];
        if (draw <= acc)
            return order[i];
    }
    return order[kept - 1];
}

std::vector<std::int32_t> upsample_prior_tokens_2x(const std::vector<std::int32_t>& tokens,
                                                   std::int32_t token_h, std::int32_t token_w) {
    if (token_h <= 0 || token_w <= 0)
        throw std::invalid_argument("glm_image token grid dimensions must be positive");
    const std::size_t expected =
        static_cast<std::size_t>(token_h) * static_cast<std::size_t>(token_w);
    if (tokens.size() != expected)
        throw std::invalid_argument("glm_image prior token count does not match token_h * token_w");
    const std::int32_t out_h = token_h * 2;
    const std::int32_t out_w = token_w * 2;
    std::vector<std::int32_t> out(static_cast<std::size_t>(out_h) *
                                  static_cast<std::size_t>(out_w));
    for (std::int32_t r = 0; r < out_h; ++r) {
        const std::size_t src_r = static_cast<std::size_t>(r / 2);
        for (std::int32_t c = 0; c < out_w; ++c) {
            const std::size_t src_c = static_cast<std::size_t>(c / 2);
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(out_w) +
                static_cast<std::size_t>(c)] =
                tokens[src_r * static_cast<std::size_t>(token_w) + src_c];
        }
    }
    return out;
}

} // namespace trtmc::glm_image
