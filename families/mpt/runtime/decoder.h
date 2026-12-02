/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <memory>
#include <stdexcept>
#include <utility>

namespace trtmc::mpt {

template <class Engine>
class Decoder {
  public:
    explicit Decoder(std::unique_ptr<Engine> engine) : engine_(std::move(engine)) {}

    TensorMap forward(std::vector<std::int32_t>& ids) {
        if (!engine_)
            throw std::runtime_error("MPT decoder is unavailable after a failed forward");
        try {
            return engine_->forward({
                {"token_ids",
                 Tensor{ids.data(), {static_cast<std::int64_t>(ids.size())}, DType::kInt32}},
            });
        } catch (...) {
            // A failed enqueue can leave an upload pending. Keep the request's
            // token storage alive through the drain attempt and module teardown.
            try {
                engine_->sync();
            } catch (...) {
                // Retire an engine whose stream failed to drain as well.
            }
            engine_.reset();
            throw;
        }
    }

  private:
    std::unique_ptr<Engine> engine_;
};

} // namespace trtmc::mpt
