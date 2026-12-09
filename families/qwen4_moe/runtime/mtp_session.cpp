/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "mtp_session.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace trtmc::qwen4_moe {
namespace {

using Rows = NativeDecoder::Rows;

int32_t proposal(const std::vector<float>& logits, int vocab) {
    if (vocab < 1 || logits.size() < static_cast<std::size_t>(vocab) ||
        !std::all_of(
            logits.begin(), logits.begin() + vocab, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid Qwen4-MoE predictor distribution");
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.begin() + vocab) -
                                logits.begin());
}
Position text_position(int32_t p) {
    return {p, p, p};
}
} // namespace

void MtpSession::observe(const NativeDecoder::Feedback& block, const std::vector<Position>& pos) {
    const size_t kHidden = decoder_.hidden_size(), kBus = decoder_.bus_size();
    const size_t n = pos.size();
    if (!n || block.embeddings.size() != n * kHidden || block.hidden.size() != n * kBus)
        throw std::invalid_argument("Inconsistent Qwen4-MoE MTP prompt feedback");
    const size_t first = previous_.empty() ? 1 : 0;
    if (first < n) {
        Rows embeds(block.embeddings.begin() + first * kHidden, block.embeddings.end()),
            feedback = previous_;
        feedback.insert(feedback.end(), block.hidden.begin(), block.hidden.end() - kBus);
        std::vector<Position> positions;
        if (!first)
            positions.push_back(anchor_);
        positions.insert(positions.end(), pos.begin(), pos.end() - 1);
        decoder_.predict(embeds, feedback, positions, false);
    }
    previous_.assign(block.hidden.end() - kBus, block.hidden.end());
    anchor_ = pos.back();
}

std::vector<int32_t> MtpSession::generate(const std::vector<float>& initial, int budget,
                                          int token_count, int32_t next_position,
                                          const Select& select) {
    const size_t kBus = decoder_.bus_size();
    if (previous_.size() != kBus || initial.empty() || budget < 1 || !decoder_.mtp_steps())
        throw std::logic_error("Qwen4-MoE MTP needs completed target prefill");
    const auto vocab = initial.size();
    auto first = select(initial.data());
    std::vector<int32_t> answer{first.first};
    int rounds = 0, proposed = 0, accepted = 0;
    bool done = first.second || budget == 1;
    while (!done) {
        const int count = std::min(decoder_.mtp_steps(), budget - static_cast<int>(answer.size()));
        const auto seed_pos = next_position + static_cast<int32_t>(answer.size()) - 1;
        std::vector<int32_t> ids{answer.back()};
        std::vector<Position> pos{text_position(seed_pos)};
        Rows feedback = previous_;
        for (int i = 0; i < count; ++i) {
            auto draft = decoder_.predict(decoder_.embed_text(ids.back()), feedback,
                                          {i ? pos[i - 1] : anchor_}, true, i == 0);
            ids.push_back(proposal(draft.logits, token_count));
            pos.push_back(text_position(seed_pos + i + 1));
            feedback = std::move(draft.hidden);
        }
        decoder_.restore_predictor();
        NativeDecoder::Feedback target;
        const auto verified = decoder_.forward(ids, pos, {}, {}, true, &target, true);
        if (verified.size() != ids.size() * vocab)
            throw std::runtime_error("Qwen4-MoE target returned incomplete MTP verification");
        ++rounds;
        proposed += count;
        int matches = 0;
        for (int i = 0; i <= count; ++i) {
            // Only target draws advance the user's sampler and token history. A mismatch emits
            // the target token; a completely matching block earns one additional target draw.
            auto actual = select(verified.data() + i * vocab);
            answer.push_back(actual.first);
            const bool match = i < count && actual.first == ids[i + 1];
            if (match)
                ++matches;
            done = actual.second || static_cast<int>(answer.size()) == budget;
            if (done || !match)
                break;
        }
        accepted += matches;
        decoder_.finish_verification(matches == count);
        if (done)
            break;
        const size_t keep = static_cast<size_t>(matches) + 1;
        ids.resize(keep);
        pos.resize(keep);
        if (matches < count)
            decoder_.forward(ids, pos, {}, {}, false, &target);
        // Rebuild the confirmed draft prefix using *target* hidden states. A rejected draft
        // cannot leak into the target recurrent, n-gram, attention, or predictor KV state.
        Rows conditioned = previous_;
        conditioned.insert(conditioned.end(), target.hidden.begin(),
                           target.hidden.begin() + (keep - 1) * kBus);
        std::vector<Position> locations{anchor_};
        locations.insert(locations.end(), pos.begin(), pos.end() - 1);
        decoder_.predict(target.embeddings, conditioned, locations, false);
        previous_.assign(target.hidden.end() - kBus, target.hidden.end());
        anchor_ = pos.back();
    }
    if (std::getenv("TRTMC_QWEN4_SPEC_STATS"))
        std::clog << "[qwen4-mtp] rounds=" << rounds << " proposed=" << proposed
                  << " accepted=" << accepted << '\n';
    return answer;
}
} // namespace trtmc::qwen4_moe
