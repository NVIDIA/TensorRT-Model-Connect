/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dflash_session.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace trtmc::qwen3_8_flash_next {
void DFlashSession::observe(const NativeDecoder::Feedback& block) {
    constexpr size_t width = 5 * 2560;
    const auto n = block.features.size() / width;
    if (!n || block.features.size() % width || n > static_cast<size_t>(decoder_.capacity() - seen_))
        throw std::invalid_argument("Invalid committed Flash-Next DFlash2 feature rows");
    if (features_.empty())
        features_.resize(static_cast<size_t>(decoder_.capacity()) * width);
    std::copy(block.features.begin(), block.features.end(),
              features_.begin() + static_cast<size_t>(seen_) * width);
    seen_ += static_cast<int>(n);
}
std::vector<int32_t> DFlashSession::generate(const NativeDecoder::Rows& initial, int budget,
                                             int32_t next_position, const Select& select) {
    if (!seen_ || !decoder_.has_dflash() || initial.empty() || budget < 1)
        throw std::logic_error("Flash-Next DFlash2 needs completed target prefill");
    const auto vocab = initial.size();
    auto sample = select(initial.data(), vocab);
    std::vector<int32_t> answer{sample.token_id};
    int rounds = 0, proposed = 0, accepted = 0;
    while (!sample.is_eos && static_cast<int>(answer.size()) < budget) {
        int count = std::min(7, budget - static_cast<int>(answer.size()));
        auto drafts = decoder_.external_proposals(answer.back(), count, seen_, features_);
        if (static_cast<int>(drafts.size()) != count)
            throw std::runtime_error("Incomplete Flash-Next DFlash2 block");
        std::vector<int32_t> ids{answer.back()};
        ids.insert(ids.end(), drafts.begin(), drafts.end());
        std::vector<Position> pos;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t p = next_position + static_cast<int32_t>(answer.size() + i) - 1;
            pos.push_back({p, p, p});
        }
        NativeDecoder::Feedback feedback;
        const auto verified = decoder_.forward(ids, pos, {}, {}, true, &feedback, true);
        if (verified.size() != ids.size() * vocab)
            throw std::runtime_error("Incomplete Flash-Next DFlash2 verification");
        int matches = 0;
        ++rounds;
        proposed += count;
        for (int i = 0; i <= count; ++i) {
            sample = select(verified.data() + i * vocab, vocab);
            answer.push_back(sample.token_id);
            const bool match = i < count && sample.token_id == drafts[i];
            if (match)
                ++matches;
            if (!match || sample.is_eos || static_cast<int>(answer.size()) == budget)
                break;
        }
        accepted += matches;
        decoder_.finish_verification(matches == count);
        if (sample.is_eos || static_cast<int>(answer.size()) == budget)
            break;
        if (matches < count) {
            ids.resize(matches + 1);
            pos.resize(matches + 1);
            decoder_.forward(ids, pos, {}, {}, false, &feedback);
        }
        observe(feedback);
    }
    if (std::getenv("TRTMC_FLASH_NEXT_SPEC_STATS"))
        std::clog << "[flash-next-dflash2] rounds=" << rounds << " proposed=" << proposed
                  << " accepted=" << accepted << '\n';
    return answer;
}
} // namespace trtmc::qwen3_8_flash_next
