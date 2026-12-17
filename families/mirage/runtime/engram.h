/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::mirage {

constexpr std::uint32_t kEngramSeed = 0x9E3779B9U;
constexpr std::uint32_t kEngramPrime = 0x01000193U;

struct EngramStepInputs {
    // [num_sites * num_tables] gather indices into [num_tables * slots, 128]
    std::vector<std::int32_t> ids;
    // [num_sites * num_tables] 1.0 when ngram is available at step t, else 0.0
    std::vector<float> valid;
};

inline EngramStepInputs compute_engram_step(const std::vector<std::int32_t>& history,
                                            std::size_t num_sites,
                                            const std::vector<std::int32_t>& orders,
                                            std::int32_t hashes, std::int32_t slots) {
    const std::size_t num_tables = orders.size() * static_cast<std::size_t>(hashes);
    const std::int64_t t = static_cast<std::int64_t>(history.size()) - 1;
    std::vector<std::int32_t> site_ids(num_tables, 0);
    std::vector<float> site_valid(num_tables, 0.0F);

    std::size_t table = 0;
    for (std::size_t oi = 0; oi < orders.size(); ++oi) {
        const std::int32_t order = orders[oi];
        for (std::int32_t h = 0; h < hashes; ++h, ++table) {
            if (t < order - 1)
                continue;
            std::uint32_t acc =
                kEngramSeed * static_cast<std::uint32_t>(oi * static_cast<std::size_t>(hashes) +
                                                         static_cast<std::size_t>(h) + 1U);
            for (std::int32_t j = 0; j < order; ++j) {
                const std::uint32_t id =
                    t - j >= 0
                        ? static_cast<std::uint32_t>(history[static_cast<std::size_t>(t - j)])
                        : 0U;
                acc = (acc ^ id) * kEngramPrime;
            }
            acc ^= (acc >> 15U);
            site_ids[table] = static_cast<std::int32_t>(
                static_cast<std::int64_t>(table) * slots +
                static_cast<std::int64_t>(acc % static_cast<std::uint32_t>(slots)));
            site_valid[table] = 1.0F;
        }
    }

    EngramStepInputs out;
    out.ids.reserve(num_sites * num_tables);
    out.valid.reserve(num_sites * num_tables);
    for (std::size_t s = 0; s < num_sites; ++s) {
        out.ids.insert(out.ids.end(), site_ids.begin(), site_ids.end());
        out.valid.insert(out.valid.end(), site_valid.begin(), site_valid.end());
    }
    return out;
}

} // namespace trtmc::mirage
