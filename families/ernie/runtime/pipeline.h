/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/ernie/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::ernie {

struct RuntimeSettings {
    std::string primary_task;
    std::int32_t hidden_size{0};
    std::int32_t vocab_size{0};
    std::int32_t max_sequence_length{0};
    std::int32_t cls_token_id{0};
    std::int32_t sep_token_id{0};
    std::int32_t pad_token_id{0};
};

class EncoderPipeline final : public internal::IModel,
                              public internal::ITextToEmbedding,
                              public internal::ITextToPooledFeatures,
                              public internal::ITextToTokenFeatures {
  public:
    EncoderPipeline(std::unique_ptr<ITrtModule> engine,
                    std::shared_ptr<const WordPieceTokenizer> tokenizer, RuntimeSettings settings);

    const char* task() const noexcept override { return settings_.primary_task.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::SemanticEmbeddingResult run(const internal::TextToEmbeddingRequest& request,
                                          internal::ConfigView config) override;
    internal::PooledFeaturesResult run(const internal::TextToPooledFeaturesRequest& request,
                                       internal::ConfigView config) override;
    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest& request,
                                      internal::ConfigView config) override;

  private:
    struct EngineOutput {
        std::vector<float> last_hidden_state;
        std::vector<float> pooler_output;
    };

    std::vector<std::int32_t> resolve_ids(const internal::TextSource& source,
                                          bool& framed_from_text) const;
    EngineOutput forward(const std::vector<std::int32_t>& ids);
    std::vector<float> mean_pool(const std::vector<float>& states, std::size_t rows) const;

    std::unique_ptr<ITrtModule> engine_;
    std::shared_ptr<const WordPieceTokenizer> tokenizer_;
    RuntimeSettings settings_;
    std::size_t hidden_{0};
    std::mutex mutex_;
};

} // namespace trtmc::ernie
