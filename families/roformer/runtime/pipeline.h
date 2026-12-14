/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/roformer/runtime/config.h"
#include "families/roformer/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace trtmc::roformer {

class RoFormerPipeline final : public internal::IModel, public internal::IMaskedTextToTokenScores {
  public:
    RoFormerPipeline(std::unique_ptr<ITrtModule> encoder,
                     std::unique_ptr<SmilesSpeTokenizer> tokenizer, RuntimeConfig config);

    const char* task() const noexcept override {
        return internal::IMaskedTextToTokenScores::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView options) override;

  private:
    std::pair<std::vector<std::int32_t>, std::size_t>
    prepare_inputs(const internal::TextSource& source) const;
    std::vector<std::int64_t> output_shape() const {
        return {config_.sequence_length, config_.vocab_size};
    }

    // Retain upload buffers if sync fails after forward throws, outliving encoder_ teardown.
    std::vector<std::int32_t> failed_input_;
    std::vector<std::int32_t> failed_attention_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<SmilesSpeTokenizer> tokenizer_;
    RuntimeConfig config_;
    bool failed_{false};
    std::mutex mutex_;
};

} // namespace trtmc::roformer
