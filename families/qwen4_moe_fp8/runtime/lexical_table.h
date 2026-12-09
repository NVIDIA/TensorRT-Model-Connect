/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/bundle.h"

#include <cstdint>
#include <vector>

namespace trtmc::qwen4_moe_fp8 {
class LexicalTable {
  public:
    explicit LexicalTable(const BundleReader& bundle);
    std::vector<std::uint8_t> rows(const std::vector<std::int64_t>& ids) const;

  private:
    BundleReader reader_;
    std::uint64_t row_count_{};
};
} // namespace trtmc::qwen4_moe_fp8
