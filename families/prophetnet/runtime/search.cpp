/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/prophetnet/runtime/search.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::prophetnet {
namespace {

struct Beam {
    Tokens tokens;
    double score;
};

struct Candidate {
    double score;
    std::size_t parent;
    std::int32_t id;
};

bool ranked_before(const Candidate& a, const Candidate& b) {
    if (a.score != b.score)
        return a.score > b.score;
    if (a.parent != b.parent)
        return a.parent < b.parent;
    return a.id < b.id;
}

void add_candidates(std::vector<Candidate>& candidates, const Beam& beam, std::size_t parent,
                    std::size_t vocab, const NextLogits& forward) {
    const auto values = forward(beam.tokens);
    if (values.size() != vocab || !std::all_of(values.begin(), values.end(),
                                               [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Invalid ProphetNet decoder logits");
    const double maximum = *std::max_element(values.begin(), values.end());
    double sum = 0.0;
    for (double value : values)
        sum += std::exp(value - maximum);
    const double log_sum = std::log(sum);

    std::vector<bool> repeated(vocab);
    const auto length = beam.tokens.size();
    for (std::size_t i = 0; i + 2 < length; ++i) {
        if (beam.tokens[i] == beam.tokens[length - 2] &&
            beam.tokens[i + 1] == beam.tokens[length - 1])
            repeated[beam.tokens[i + 2]] = true;
    }
    for (std::size_t id = 0; id < vocab; ++id) {
        if (!repeated[id])
            candidates.push_back({beam.score + ((values[id] - maximum) - log_sum), parent,
                                  static_cast<std::int32_t>(id)});
    }
}

} // namespace

Tokens generate(std::int32_t start, std::int32_t eos, std::size_t steps, std::size_t vocab,
                std::size_t beams, const NextLogits& forward) {
    if (vocab < 4 || vocab > 65536 || beams == 0 || beams > 4 || steps > 510 || start < 0 ||
        eos < 0 || static_cast<std::size_t>(start) >= vocab ||
        static_cast<std::size_t>(eos) >= vocab)
        throw std::invalid_argument("Invalid ProphetNet generation parameters");
    if (steps == 0)
        return {};
    std::vector<Beam> alive{{{start}, 0.0}};
    std::vector<Beam> finished;
    std::vector<Candidate> candidates;
    candidates.reserve(beams * vocab);

    for (std::size_t step = 1; step <= steps; ++step) {
        candidates.clear();
        for (std::size_t parent = 0; parent < alive.size(); ++parent)
            add_candidates(candidates, alive[parent], parent, vocab, forward);
        if (candidates.empty())
            throw std::runtime_error("ProphetNet search exhausted all continuations");
        const auto keep = std::min(beams * 2, candidates.size());
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(),
                          ranked_before);

        std::vector<Beam> next;
        for (std::size_t rank = 0; rank < keep; ++rank) {
            const auto& candidate = candidates[rank];
            const bool eos_selected = candidate.id == eos;
            if ((eos_selected && rank >= beams) || (!eos_selected && next.size() == beams))
                continue;
            Tokens sequence = alive[candidate.parent].tokens;
            sequence.push_back(candidate.id);
            if (eos_selected) {
                const auto length = static_cast<double>(step);
                finished.push_back({std::move(sequence), candidate.score / (length * length)});
            } else {
                next.push_back({std::move(sequence), candidate.score});
            }
        }
        if (finished.size() >= beams || next.empty())
            break;
        if (step == steps) {
            const auto length = static_cast<double>(step);
            for (auto& beam : next) {
                beam.score /= length * length;
                finished.push_back(std::move(beam));
            }
        }
        alive = std::move(next);
    }
    const auto best =
        std::max_element(finished.begin(), finished.end(),
                         [](const Beam& a, const Beam& b) { return a.score < b.score; });
    if (best == finished.end())
        throw std::runtime_error("ProphetNet search produced no sequence");
    return {best->tokens.begin() + 1, best->tokens.end()};
}

} // namespace trtmc::prophetnet
