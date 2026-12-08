/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/squeezebert/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>

namespace trtmc::squeezebert {

struct RuntimeConfig {
    int32_t max_sequence_length;
    int32_t hidden_size;
    int32_t vocab_size;
    int32_t pad_id;
};

class Pipeline final : public internal::IModel,
                       public internal::ITextToTokenFeatures,
                       public internal::ITextToPooledFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, Tokenizer tokenizer, RuntimeConfig config,
             std::string primary_task);

    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;

    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest& request,
                                      internal::ConfigView config) override;
    internal::PooledFeaturesResult run(const internal::TextToPooledFeaturesRequest& request,
                                       internal::ConfigView config) override;

  private:
    std::vector<int32_t> token_ids(const internal::TextSource& text) const;
    std::vector<float> infer(const std::vector<int32_t>& ids, bool pooled);

    std::unique_ptr<ITrtModule> encoder_;
    Tokenizer tokenizer_;
    RuntimeConfig config_;
    std::string primary_task_;
    std::mutex encoder_mutex_;
};

} // namespace trtmc::squeezebert
