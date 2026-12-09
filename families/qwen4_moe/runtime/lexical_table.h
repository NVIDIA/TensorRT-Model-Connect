/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/bundle.h"

#include <cstdint>
#include <filesystem>
#include <istream>
#include <vector>

namespace trtmc::qwen4_moe {

// Validate that parent is safe against untrusted entry replacement (owned by euid or root, and
// sticky if group/world-writable) and create an unlinked owner-only scratch file descriptor.
int open_safe_scratch_file(const std::filesystem::path& parent, bool allow_tmpfile = true);

// Read requested BF16 rows from a contiguous binary table of [table_rows, head_dim] uint16 values.
std::vector<std::uint16_t> read_ple_bf16_rows(std::istream& source, std::uint64_t section_start,
                                              std::uint64_t section_bytes, std::size_t head_dim,
                                              std::size_t num_heads,
                                              const std::vector<std::int64_t>& row_ids);

class LexicalTable {
  public:
    explicit LexicalTable(const BundleReader& bundle);

    LexicalTable(const LexicalTable&) = delete;
    LexicalTable& operator=(const LexicalTable&) = delete;

    std::vector<std::uint16_t> rows(const std::vector<std::int64_t>& ids, bool fp16 = false);
    std::size_t head_dim() const noexcept { return head_dim_; }
    std::size_t num_heads() const noexcept { return num_heads_; }

  private:
    BundleReader bundle_; // Copies retain the original validated file handle.
    std::vector<std::uint16_t> fp16_lut_;
    std::uint64_t bytes_{0};
    std::size_t head_dim_{0};
    std::size_t num_heads_{0};
};

} // namespace trtmc::qwen4_moe
