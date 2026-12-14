/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "mtp_session.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_fp16.h>
#include <iostream>
#include <stdexcept>

namespace trtmc::qwen3_8_flash_next {
namespace {
constexpr size_t kHidden = 2560, kBus = 4 * kHidden;
using Rows = NativeDecoder::Rows;

int32_t proposal(const Rows& logits) {
    if (logits.empty())
        throw std::runtime_error("Empty Flash-Next predictor distribution");
    float best = 0.F;
    int32_t result = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        __half_raw raw{};
        raw.x = logits[i];
        const float x = __half2float(static_cast<__half>(raw));
        if (!std::isfinite(x))
            throw std::runtime_error("Non-finite Flash-Next predictor logits");
        if (!i || x > best) {
            best = x;
            result = static_cast<int32_t>(i);
        }
    }
    return result;
}
Position text_position(int32_t p) {
    return {p, p, p};
}
} // namespace

void MtpSession::observe(const NativeDecoder::Feedback& block, const std::vector<Position>& pos) {
    const size_t n = pos.size();
    if (!n || block.embeddings.size() != n * kHidden || block.hidden.size() != n * kBus)
        throw std::invalid_argument("Inconsistent Flash-Next MTP prompt feedback");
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

std::vector<int32_t> MtpSession::generate(const Rows& initial, int budget, int32_t next_position,
                                          const Select& select) {
    if (previous_.size() != kBus || initial.empty() || budget < 1 || !decoder_.mtp_steps())
        throw std::logic_error("Flash-Next MTP needs completed target prefill");
    const auto vocab = initial.size();
    auto first = select(initial.data(), vocab);
    std::vector<int32_t> answer{first.token_id};
    int rounds = 0, proposed = 0, accepted = 0;
    bool done = first.is_eos || budget == 1;
    while (!done) {
        const int count = std::min(decoder_.mtp_steps(), budget - static_cast<int>(answer.size()));
        const auto seed_pos = next_position + static_cast<int32_t>(answer.size()) - 1;
        std::vector<int32_t> ids{answer.back()};
        std::vector<Position> pos{text_position(seed_pos)};
        Rows feedback = previous_;
        for (int i = 0; i < count; ++i) {
            auto draft = decoder_.predict(decoder_.embed_text({ids.back()}), feedback,
                                          {i ? pos[i - 1] : anchor_}, true, i == 0);
            ids.push_back(proposal(draft.logits));
            pos.push_back(text_position(seed_pos + i + 1));
            feedback = std::move(draft.hidden);
        }
        decoder_.restore_predictor();
        NativeDecoder::Feedback target;
        const auto verified = decoder_.forward(ids, pos, {}, {}, true, &target, true);
        if (verified.size() != ids.size() * vocab)
            throw std::runtime_error("Flash-Next target returned incomplete MTP verification");
        ++rounds;
        proposed += count;
        int matches = 0;
        for (int i = 0; i <= count; ++i) {
            // Only target draws advance the user's sampler and token history. A mismatch emits
            // the target token; a completely matching block earns one additional target draw.
            auto actual = select(verified.data() + i * vocab, vocab);
            answer.push_back(actual.token_id);
            const bool match = i < count && actual.token_id == ids[i + 1];
            if (match)
                ++matches;
            done = actual.is_eos || static_cast<int>(answer.size()) == budget;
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
    if (std::getenv("TRTMC_FLASH_NEXT_SPEC_STATS"))
        std::clog << "[flash-next-mtp] rounds=" << rounds << " proposed=" << proposed
                  << " accepted=" << accepted << '\n';
    return answer;
}
} // namespace trtmc::qwen3_8_flash_next
