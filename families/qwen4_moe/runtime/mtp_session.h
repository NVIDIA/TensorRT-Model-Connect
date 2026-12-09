/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "native_decoder.h"

#include <utility>

namespace trtmc::qwen4_moe {

// Each predictor position combines the original target feedback with the next token's
// embedding. Keep only the boundary row across prompt chunks, including at visual spans.
class MtpSession {
  public:
    explicit MtpSession(NativeDecoder& decoder) : decoder_(decoder) {}
    void observe(const NativeDecoder::Feedback& block, const std::vector<Position>& positions);
    using Select = std::function<std::pair<std::int32_t, bool>(const float*)>;
    std::vector<std::int32_t> generate(const std::vector<float>& initial, int budget,
                                       int token_count, std::int32_t next_position,
                                       const Select& select);

  private:
    NativeDecoder& decoder_;
    NativeDecoder::Rows previous_;
    Position anchor_{};
};
} // namespace trtmc::qwen4_moe
