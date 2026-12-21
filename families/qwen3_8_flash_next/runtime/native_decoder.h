/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "ngram.h"
#include "positions.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace trtmc::qwen3_8_flash_next {

class NativeDecoder {
  public:
    using Rows = std::vector<std::uint16_t>;
    struct Feedback {
        Rows embeddings; // resolved token or visual embeddings, width 2560
        Rows hidden;     // final four residual streams, width 10240
        Rows features;   // DFlash2 post-layer stream means, packed by token then layer
    };
    struct Prediction {
        Rows hidden, logits;
    };
    using ReadSection = std::function<std::vector<char>(const std::string&)>;
    using ReadRows = std::function<std::vector<std::uint8_t>(const std::vector<std::int64_t>&)>;
    NativeDecoder(IBackend& backend, const ReadSection& read, ReadRows read_rows);
    ~NativeDecoder();
    void reset();
    int capacity() const;
    int max_chunk() const;
    int mtp_steps() const;
    bool has_dflash() const;
    std::vector<std::int32_t> external_proposals(std::int32_t anchor, int count, int seen,
                                                 const Rows& features);
    Rows embed_text(const std::vector<std::int32_t>& ids);
    Prediction predict(const Rows& embeddings, const Rows& feedback,
                       const std::vector<Position>& positions, bool want_logits,
                       bool bookmark = false);
    void restore_predictor();
    void finish_verification(bool commit);
    // Packed media vectors [number of marked positions,2560], in token order.
    // The returned FP16 vocabulary row contains the next-token logits; empty
    // when prefill does not request logits. No committed states change on failure.
    std::vector<std::uint16_t> forward(const std::vector<std::int32_t>& ids,
                                       const std::vector<Position>& positions,
                                       const std::vector<std::uint8_t>& media_mask,
                                       const std::vector<std::uint16_t>& media, bool want_logits,
                                       Feedback* feedback = nullptr, bool verify_block = false);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace trtmc::qwen3_8_flash_next
