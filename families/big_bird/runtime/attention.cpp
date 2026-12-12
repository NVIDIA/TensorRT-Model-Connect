/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/big_bird/runtime/attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::big_bird {

std::vector<float> attention_bias(Span<const std::uint8_t> keep, Span<const std::uint8_t> blocked) {
    const auto length = keep.size();
    if (length == 0 || length > kMaxSequenceLength ||
        (!blocked.empty() && blocked.size() != length * length))
        throw std::invalid_argument("Invalid BigBird attention mask size");
    const auto is_bit = [](std::uint8_t flag) { return flag <= 1; };
    if (!std::all_of(keep.begin(), keep.end(), is_bit) ||
        (!blocked.empty() && !std::all_of(blocked.begin(), blocked.end(), is_bit)))
        throw std::invalid_argument("BigBird attention masks must contain 0 or 1");

    constexpr std::size_t block_size = 64;
    constexpr std::size_t random_blocks = 3;
    const bool dense = length <= (5 + 2 * random_blocks) * block_size;
    const auto last = (length - 1) / block_size;
    const float global_repeat = std::log(static_cast<float>(random_blocks + 1));
    const float excluded = -std::numeric_limits<float>::infinity();
    std::vector<float> bias(length * length, excluded);
    for (std::size_t q = 0; q < length; ++q) {
        const auto block = q / block_size;
        const bool global_query = dense || block == 0 || block == last;
        bool has_key = false;
        for (std::size_t k = 0; k < length; ++k) {
            const auto index = q * length + k;
            if (!keep[k] || (!blocked.empty() && blocked[index]))
                continue;
            const auto key = k / block_size;
            const bool nearby = key + 1 >= block && key <= block + 1;
            if (!global_query && key != 0 && key != last && !nearby)
                continue;
            // The eval reference's three random slots all gather block zero.
            // Adding log(4) once preserves their multiplicity in the softmax.
            bias[index] = !global_query && key == 0 ? global_repeat : 0.0F;
            has_key = true;
        }
        if (!has_key) {
            if (keep[q])
                throw std::invalid_argument("A BigBird query has no visible key");
            // This row cannot contribute to a valid query or prediction.
            bias[q * length + q] = 0.0F;
        }
    }
    return bias;
}

} // namespace trtmc::big_bird
