/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "native_decoder.h"
#include "sampler.h"

namespace trtmc::qwen3_8_flash_next {

// Only committed target rows condition subsequent DFlash2 blocks.
class DFlashSession {
  public:
    explicit DFlashSession(NativeDecoder& decoder) : decoder_(decoder) {}
    void observe(const NativeDecoder::Feedback& block);
    using Select = std::function<FlashNextSampleResult(const std::uint16_t*, std::size_t)>;
    std::vector<std::int32_t> generate(const NativeDecoder::Rows& initial, int budget,
                                       std::int32_t next_position, const Select& select);

  private:
    NativeDecoder& decoder_;
    NativeDecoder::Rows features_;
    int seen_{0};
};
} // namespace trtmc::qwen3_8_flash_next
