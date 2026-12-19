/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "native_decoder.h"
#include "sampler.h"

namespace trtmc::qwen3_8_flash_next {

// Each predictor position combines the original target feedback with the next token's
// embedding. Keep only the boundary row across prompt chunks, including at visual spans.
class MtpSession {
  public:
    explicit MtpSession(NativeDecoder& decoder) : decoder_(decoder) {}
    void observe(const NativeDecoder::Feedback& block, const std::vector<Position>& positions);
    using Select = std::function<FlashNextSampleResult(const std::uint16_t*, std::size_t)>;
    std::vector<std::int32_t> generate(const NativeDecoder::Rows& initial, int budget,
                                       std::int32_t next_position, const Select& select);

  private:
    NativeDecoder& decoder_;
    NativeDecoder::Rows previous_;
    Position anchor_{};
};
} // namespace trtmc::qwen3_8_flash_next
