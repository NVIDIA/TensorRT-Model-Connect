/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/ibert/runtime/config.h"
#include "families/ibert/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::ibert {

class IBertPipeline final : public internal::IModel, public internal::IMaskedTextToTokenScores {
  public:
    IBertPipeline(std::unique_ptr<ITrtModule> encoder,
                  std::shared_ptr<const ByteLevelBpeTokenizer> tokenizer, RuntimeConfig config);

    const char* task() const noexcept override;
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView options) override;

  private:
    std::vector<std::int64_t> output_shape() const;

    // Retained before encoder_ so any in-flight upload buffers outlive module teardown on error.
    std::vector<std::int32_t> failed_input_ids_;
    std::vector<std::int32_t> failed_position_ids_;
    std::vector<std::int32_t> failed_attention_mask_;
    std::unique_ptr<ITrtModule> encoder_;
    std::shared_ptr<const ByteLevelBpeTokenizer> tokenizer_;
    RuntimeConfig config_;
    bool failed_ = false;
    std::mutex mutex_;
};

} // namespace trtmc::ibert
