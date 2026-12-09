/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dflash_session.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace trtmc::qwen4_moe {
void DFlashSession::observe(const NativeDecoder::Feedback& block) {
    const size_t width = 5 * static_cast<size_t>(decoder_.hidden_size());
    const auto n = block.features.size() / width;
    if (!n || block.features.size() % width || n > static_cast<size_t>(decoder_.capacity() - seen_))
        throw std::invalid_argument("Invalid committed Qwen4-MoE DFlash2 feature rows");
    if (features_.empty())
        features_.resize(static_cast<size_t>(decoder_.capacity()) * width);
    std::copy(block.features.begin(), block.features.end(),
              features_.begin() + static_cast<size_t>(seen_) * width);
    seen_ += static_cast<int>(n);
}
std::vector<int32_t> DFlashSession::generate(const std::vector<float>& initial, int budget,
                                             int32_t next_position, const Select& select) {
    if (!seen_ || !decoder_.has_dflash() || initial.empty() || budget < 1)
        throw std::logic_error("Qwen4-MoE DFlash2 needs completed target prefill");
    const auto vocab = initial.size();
    auto sample = select(initial.data());
    std::vector<int32_t> answer{sample.first};
    int rounds = 0, proposed = 0, accepted = 0;
    while (!sample.second && static_cast<int>(answer.size()) < budget) {
        int count = std::min(7, budget - static_cast<int>(answer.size()));
        const auto tree = decoder_.external_tree(answer.back(), count, seen_, features_);
        if (tree.empty() || tree.front().token != answer.back() || tree.front().parent != -1)
            throw std::runtime_error("Incomplete Qwen4-MoE DFlash2 root");
        if (decoder_.draft_top_k() > 1) {
            const int base_position = next_position + static_cast<int32_t>(answer.size()) - 1;
            // Native hybrid layers use linear recurrent/PLE plans. Verify every candidate
            // on its root-to-leaf path from the same immutable target state. In contrast the
            // complete Edge offload evaluates these paths with its packed tree engine.
            std::vector<bool> leaf(tree.size(), true), visited(tree.size(), false);
            std::vector<std::pair<int32_t, bool>> next(tree.size());
            for (size_t i = 1; i < tree.size(); ++i)
                leaf.at(static_cast<size_t>(tree[i].parent)) = false;
            for (size_t i = 0; i < tree.size(); ++i) {
                if (!leaf[i])
                    continue;
                std::vector<int> path;
                for (int parent = static_cast<int>(i); parent >= 0; parent = tree[parent].parent)
                    path.push_back(parent);
                std::reverse(path.begin(), path.end());
                std::vector<int32_t> ids;
                std::vector<Position> pos;
                for (int node : path) {
                    ids.push_back(tree[node].token);
                    const auto p = base_position + tree[node].depth;
                    pos.push_back({p, p, p});
                }
                auto rows = decoder_.forward(ids, pos, {}, {}, true, nullptr, true);
                decoder_.finish_verification(false);
                if (rows.size() != vocab * path.size())
                    throw std::runtime_error("Incomplete Qwen4-MoE tree verification");
                for (size_t j = 0; j < path.size(); ++j) {
                    const auto node = path[j];
                    if (!visited[node]) {
                        next[node] = select(rows.data() + j * vocab);
                        visited[node] = true;
                    }
                }
            }
            ++rounds;
            proposed += static_cast<int>(tree.size()) - 1;
            int node = 0;
            std::vector<int32_t> keep;
            std::vector<Position> pos;
            while (true) {
                if (!visited[node])
                    throw std::logic_error("Unverified Qwen4-MoE tree node");
                keep.push_back(tree[node].token);
                const auto p = base_position + tree[node].depth;
                pos.push_back({p, p, p});
                sample = next[node];
                answer.push_back(sample.first);
                auto child = std::find_if(tree.begin() + 1, tree.end(), [&](const auto& x) {
                    return x.parent == node && x.token == sample.first;
                });
                if (child != tree.end())
                    ++accepted;
                if (child == tree.end() || sample.second ||
                    static_cast<int>(answer.size()) == budget)
                    break;
                node = static_cast<int>(child - tree.begin());
            }
            if (!sample.second && static_cast<int>(answer.size()) < budget) {
                NativeDecoder::Feedback confirmed;
                decoder_.forward(keep, pos, {}, {}, false, &confirmed);
                observe(confirmed);
            }
            continue;
        }
        if (static_cast<int>(tree.size()) != count + 1)
            throw std::runtime_error("Incomplete Qwen4-MoE DFlash2 chain");
        std::vector<int32_t> drafts;
        for (size_t i = 1; i < tree.size(); ++i)
            drafts.push_back(tree[i].token);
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
            throw std::runtime_error("Incomplete Qwen4-MoE DFlash2 verification");
        int matches = 0;
        ++rounds;
        proposed += count;
        for (int i = 0; i <= count; ++i) {
            sample = select(verified.data() + i * vocab);
            answer.push_back(sample.first);
            const bool match = i < count && sample.first == drafts[i];
            if (match)
                ++matches;
            if (!match || sample.second || static_cast<int>(answer.size()) == budget)
                break;
        }
        accepted += matches;
        decoder_.finish_verification(matches == count);
        if (sample.second || static_cast<int>(answer.size()) == budget)
            break;
        if (matches < count) {
            ids.resize(matches + 1);
            pos.resize(matches + 1);
            decoder_.forward(ids, pos, {}, {}, false, &feedback);
        }
        observe(feedback);
    }
    if (std::getenv("TRTMC_QWEN4_SPEC_STATS"))
        std::clog << "[qwen4-dflash2] rounds=" << rounds << " proposed=" << proposed
                  << " accepted=" << accepted << " draft_top_k=" << decoder_.draft_top_k() << '\n';
    return answer;
}
} // namespace trtmc::qwen4_moe
