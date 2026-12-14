/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "positions.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace trtmc::qwen4_moe {

class NativeDecoder {
  public:
    using ReadSection = std::function<std::vector<char>(const std::string&)>;
    using ReadRows = std::function<std::vector<std::uint16_t>(const std::vector<std::int64_t>&)>;

    NativeDecoder(IBackend& backend, const ReadSection& read_section, ReadRows read_rows);
    ~NativeDecoder();

    NativeDecoder(const NativeDecoder&) = delete;
    NativeDecoder& operator=(const NativeDecoder&) = delete;

    std::int32_t capacity() const noexcept;
    std::int32_t max_chunk() const noexcept;
    std::int32_t vocab_size() const noexcept;
    std::int32_t hidden_size() const noexcept;

    void reset();

    std::vector<float> forward(const std::vector<std::int32_t>& ids,
                               const std::vector<Position>& positions,
                               const std::vector<std::uint8_t>& media_mask,
                               const std::vector<std::uint16_t>& media_bf16, bool want_logits);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::qwen4_moe
