/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::nllb_moe {

struct RuntimeConfig {
    int32_t width;
    int32_t vocab_size;
    int32_t pad_id;
    int32_t max_sequence_length;
};

struct Stage {
    std::unique_ptr<ITrtModule> engine;
    bool needs_router_mask;
};

class Pipeline final : public internal::IModel, public internal::ITextEncoderDecoderHiddenStates {
  public:
    Pipeline(RuntimeConfig config, std::vector<Stage> encoder, std::vector<Stage> decoder);
    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::EncoderDecoderStatesResult
    run(const internal::TextEncoderDecoderHiddenStatesRequest& request,
        internal::ConfigView config) override;

  private:
    RuntimeConfig config_;
    std::vector<Stage> encoder_;
    std::vector<Stage> decoder_;
    std::mutex execution_mutex_;
};

} // namespace trtmc::nllb_moe
