/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "native_decoder.h"

#include <utility>

namespace trtmc::qwen4_moe {

// Only committed target rows condition subsequent DFlash2 blocks.
class DFlashSession {
  public:
    explicit DFlashSession(NativeDecoder& decoder) : decoder_(decoder) {}
    void observe(const NativeDecoder::Feedback& block);
    using Select = std::function<std::pair<std::int32_t, bool>(const float*)>;
    std::vector<std::int32_t> generate(const std::vector<float>& initial, int budget,
                                       std::int32_t next_position, const Select& select);

  private:
    NativeDecoder& decoder_;
    NativeDecoder::Rows features_;
    int seen_{0};
};
} // namespace trtmc::qwen4_moe
