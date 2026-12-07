/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/musicflamingo/runtime/frontend.h"
#include "families/musicflamingo/runtime/runtime_config.h"
#include "families/musicflamingo/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_module.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::musicflamingo {

// Greedy audio-conditioned generation: log-mel front end, encoder engine, prompt prefill in
// launches of at most `prefill_rows` rows, then one decoder row per token until
// an end-of-sequence token or the token budget.
class MusicFlamingoPipeline final : public internal::IModel, public internal::IAudioTextToText {
  public:
    explicit MusicFlamingoPipeline(const FamilyContext& context);

    const char* task() const noexcept override { return internal::IAudioTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::AudioTextToTextRequest& request,
                   internal::ConfigView config) override;

  private:
    void validate_engines() const;
    void reset_caches();
    std::vector<float> run_rows(ITrtModule& module, const char* embeds, std::int64_t rows,
                                std::int64_t position);
    std::size_t row_bytes() const noexcept;

    RuntimeConfig config_;
    std::unique_ptr<ITrtModule> encoder_, prefill_, decode_;
    std::vector<char> embeddings_;
    std::vector<float> mel_filters_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::mutex mutex_;
};

} // namespace trtmc::musicflamingo
