/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/bundle.h"

#include <cstdint>
#include <vector>

namespace trtmc::qwen3_8_flash_next {
// Read only the requested packed rows through validated section handles.
class LexicalTable {
  public:
    explicit LexicalTable(const BundleReader& bundle);
    LexicalTable(const LexicalTable&) = delete;
    LexicalTable& operator=(const LexicalTable&) = delete;
    std::vector<std::uint8_t> rows(const std::vector<std::int64_t>& ids);

  private:
    std::vector<std::int64_t> ends_;
    std::vector<BundleSectionHandle> shards_;
};
} // namespace trtmc::qwen3_8_flash_next
