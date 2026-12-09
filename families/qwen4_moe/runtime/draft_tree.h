/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trtmc::qwen4_moe {
struct DraftNode {
    std::int32_t token, parent, depth;
    float log_probability;
};

// Expand highest-probability prefixes first. Each distribution is conditional on
// BOTH draft position and predecessor token; normalizing only the K retained
// entries would bias probabilities between different branches.
template <typename Score>
std::vector<DraftNode> grow_draft_tree(int anchor, int depth, int width, int limit, Score score) {
    if (depth < 1 || depth > 7 || width < 1 || width > 16 || limit < 2 || limit > 64)
        throw std::invalid_argument("Invalid Qwen4-MoE DFlash2 tree geometry");
    auto lower_priority = [](const DraftNode& a, const DraftNode& b) {
        if (a.log_probability != b.log_probability)
            return a.log_probability < b.log_probability;
        if (a.parent != b.parent)
            return a.parent > b.parent;
        return a.token > b.token;
    };
    std::priority_queue<DraftNode, std::vector<DraftNode>, decltype(lower_priority)> pending(
        lower_priority);
    pending.push({anchor, -1, 0, 0.F});
    using Distribution = std::vector<std::pair<int, float>>;
    std::map<std::pair<int, int>, Distribution> conditional;
    std::vector<DraftNode> nodes;
    while (!pending.empty() && static_cast<int>(nodes.size()) < limit) {
        const auto current = pending.top();
        pending.pop();
        const int parent = static_cast<int>(nodes.size());
        nodes.push_back(current);
        if (current.depth == depth || static_cast<int>(nodes.size()) == limit)
            continue;
        auto [it, inserted] = conditional.try_emplace({current.depth, current.token});
        if (inserted) {
            auto values = score(current.depth, current.token);
            if (static_cast<int>(values.size()) < width)
                throw std::runtime_error("Incomplete Qwen4-MoE DFlash2 candidate support");
            for (const auto& entry : values)
                if (!std::isfinite(entry.second))
                    throw std::runtime_error("Non-finite Qwen4-MoE DFlash2 selector value");
            std::sort(values.begin(), values.end(), [](auto a, auto b) {
                return a.second == b.second ? a.first < b.first : a.second > b.second;
            });
            const float peak = values.front().second;
            float mass = 0.F;
            for (const auto& entry : values)
                mass += std::exp(entry.second - peak);
            values.resize(width);
            for (auto& entry : values)
                entry.second = (entry.second - peak) - std::log(mass);
            it->second = std::move(values);
        }
        for (const auto& entry : it->second)
            pending.push(
                {entry.first, parent, current.depth + 1, current.log_probability + entry.second});
    }
    return nodes;
}
} // namespace trtmc::qwen4_moe
