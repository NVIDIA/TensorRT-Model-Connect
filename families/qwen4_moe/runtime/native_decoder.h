/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "draft_tree.h"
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
    using Rows = std::vector<std::uint16_t>;
    struct Feedback {
        Rows features;   // ordered next-layer mixer rows for the external DFlash2 predictor
        Rows embeddings; // token embeddings with real media features substituted
        Rows hidden;     // final, uncollapsed residual streams
    };
    struct Prediction {
        Rows hidden;
        std::vector<float> logits;
    };
    std::int32_t mtp_steps() const noexcept;
    std::int32_t bus_size() const noexcept;
    bool has_dflash() const noexcept;
    int draft_top_k() const noexcept;
    std::vector<DraftNode> external_tree(std::int32_t anchor, int count, int seen,
                                         const Rows& features);
    Rows embed_text(std::int32_t id);
    Prediction predict(const Rows& embeddings, const Rows& feedback,
                       const std::vector<Position>& positions, bool want_logits,
                       bool bookmark = false);
    void restore_predictor();
    using ReadSection = std::function<std::vector<char>(const std::string&)>;
    using ReadRows = std::function<std::vector<std::uint16_t>(const std::vector<std::int64_t>&)>;

    NativeDecoder(IBackend& backend, const ReadSection& read_section, ReadRows read_rows,
                  DType dtype = DType::kBFloat16);
    ~NativeDecoder();

    NativeDecoder(const NativeDecoder&) = delete;
    NativeDecoder& operator=(const NativeDecoder&) = delete;

    std::int32_t capacity() const noexcept;
    std::int32_t max_chunk() const noexcept;
    std::int32_t vocab_size() const noexcept;
    std::int32_t hidden_size() const noexcept;

    void reset();
    // Discard rejected candidate KV deltas, recurrent states, and n-gram history together.
    void finish_verification(bool commit);

    std::vector<float> forward(const std::vector<std::int32_t>& ids,
                               const std::vector<Position>& positions,
                               const std::vector<std::uint8_t>& media_mask,
                               const std::vector<std::uint16_t>& media_bf16, bool want_logits,
                               Feedback* feedback = nullptr, bool verify_block = false);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::qwen4_moe
