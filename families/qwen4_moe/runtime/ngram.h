/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::qwen4_moe {

struct NgramLayout {
    std::array<std::uint64_t, 3> multipliers{};
    std::vector<std::int64_t> sizes;
    std::vector<std::int64_t> offsets;
    std::int32_t heads_per_ngram{0};
    std::int32_t eos{0};
    std::int32_t vocabulary_size{0};
};

struct NgramChunk {
    std::vector<std::int64_t> rows;
    std::array<std::int32_t, 2> history;
};

class NgramLookup {
  public:
    NgramLookup(NgramLayout layout, std::int64_t table_rows);

    std::array<std::int32_t, 2> initial_history() const;
    NgramChunk lookup(const std::vector<std::int32_t>& tokens,
                      std::array<std::int32_t, 2> history) const;
    std::size_t num_heads() const noexcept { return layout_.sizes.size(); }

  private:
    NgramLayout layout_;
};

} // namespace trtmc::qwen4_moe
