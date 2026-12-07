/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fsmt/runtime/search.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::fsmt {
namespace {

constexpr std::int32_t kEos = 2;

struct Beam {
    std::vector<std::int32_t> tokens;
    double score;
};

struct Candidate {
    double score;
    std::size_t beam;
    std::int32_t token;
};

bool better(const Candidate& a, const Candidate& b) {
    if (a.score != b.score)
        return a.score > b.score;
    if (a.beam != b.beam)
        return a.beam < b.beam;
    return a.token < b.token;
}

Beam extend(const Beam& beam, Candidate next) {
    auto sequence = beam.tokens;
    sequence.push_back(next.token);
    return {std::move(sequence), next.score};
}

void score_tokens(std::vector<Candidate>& output, const Beam& beam, std::size_t index,
                  Span<const float> values, std::size_t vocab) {
    if (values.size() != vocab || !std::all_of(values.begin(), values.end(),
                                               [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Invalid FSMT decoder logits");
    const double max_logit = *std::max_element(values.begin(), values.end());
    double sum = 0;
    for (const double value : values)
        sum += std::exp(value - max_logit);
    const double normalization = std::log(sum);
    for (std::size_t token = 0; token < vocab; ++token) {
        const double score = (values[token] - max_logit) - normalization + beam.score;
        output.push_back({score, index, static_cast<std::int32_t>(token)});
    }
}

} // namespace

std::vector<std::int32_t> translate(std::size_t beams, std::size_t steps, std::size_t vocab,
                                    const NextLogits& logits) {
    if (beams < 1 || beams > 5 || steps > 1024 || vocab < 4 || vocab > 42024)
        throw std::invalid_argument("Invalid FSMT search geometry");
    if (steps == 0)
        return {};
    std::vector<Beam> running{{{kEos}, 0.0}};
    std::vector<Beam> finished;
    std::vector<Candidate> candidates;
    candidates.reserve(beams * vocab);

    for (std::size_t step = 1; step <= steps && !running.empty(); ++step) {
        candidates.clear();
        for (std::size_t index = 0; index < running.size(); ++index) {
            const auto& beam = running[index];
            if (step == steps)
                candidates.push_back({beam.score, index, kEos});
            else
                score_tokens(candidates, beam, index, logits(beam.tokens), vocab);
        }
        const auto keep = std::min(candidates.size(), beams * 2);
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(), better);
        std::vector<Beam> next;
        for (std::size_t rank = 0; rank < keep; ++rank) {
            const auto& candidate = candidates[rank];
            const auto& parent = running[candidate.beam];
            if (candidate.token == kEos) {
                if (rank < beams) {
                    auto beam = extend(parent, candidate);
                    beam.score /= static_cast<double>(step);
                    finished.push_back(std::move(beam));
                }
            } else if (next.size() < beams) {
                next.push_back(extend(parent, candidate));
            }
        }
        std::stable_sort(finished.begin(), finished.end(),
                         [](const Beam& a, const Beam& b) { return a.score > b.score; });
        if (finished.size() > beams)
            finished.resize(beams);
        if (finished.size() == beams && !next.empty() &&
            next.front().score / static_cast<double>(step) <= finished.back().score)
            break;
        running = std::move(next);
    }
    if (finished.empty())
        throw std::runtime_error("FSMT beam search produced no finished sequence");
    const auto& tokens = finished.front().tokens;
    return {tokens.begin() + 1, tokens.end()};
}

} // namespace trtmc::fsmt
