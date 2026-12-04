/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/bundle.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <vector>

namespace trtmc::qwen4_moe {

// Read requested BF16 rows from a contiguous binary table of [table_rows, head_dim] uint16 values.
std::vector<std::uint16_t> read_ple_bf16_rows(std::istream& source, std::uint64_t section_start,
                                              std::uint64_t section_bytes, std::size_t head_dim,
                                              std::size_t num_heads,
                                              const std::vector<std::int64_t>& row_ids);

class LexicalTable {
  public:
    explicit LexicalTable(const BundleReader& bundle);
    ~LexicalTable();

    LexicalTable(const LexicalTable&) = delete;
    LexicalTable& operator=(const LexicalTable&) = delete;

    std::vector<std::uint16_t> rows(const std::vector<std::int64_t>& ids);
    std::size_t head_dim() const noexcept { return head_dim_; }
    std::size_t num_heads() const noexcept { return num_heads_; }

  private:
    void cleanup() noexcept;

    std::filesystem::path directory_;
    std::ifstream stream_;
    std::uint64_t bytes_{0};
    std::size_t head_dim_{0};
    std::size_t num_heads_{0};
};

} // namespace trtmc::qwen4_moe
