/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/deepseek_v4/runtime/sampler.h"
#include "families/deepseek_v4/runtime/state.h"
#include "families/deepseek_v4/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::deepseek_v4 {

struct PipelineConfig {
    std::int32_t vocab_size{0};
    std::int32_t hidden_size{0};
    std::int32_t hc_mult{0};
    std::int32_t num_experts_per_tok{0};
    std::int32_t max_sequence_length{0};
    std::vector<std::int32_t> eos_token_ids;
    std::vector<std::int32_t> hash_layers;
    std::vector<StageSpec> stages;
};

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::vector<std::unique_ptr<ITrtModule>> stages, std::unique_ptr<CacheState> state,
             std::unique_ptr<Tokenizer> tokenizer, std::vector<std::uint16_t> embeddings,
             std::vector<std::int32_t> tid2eid, PipelineConfig config);

    const char* task() const noexcept override { return internal::ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView config) override;

  private:
    TextResult generate_tokens(const std::vector<std::int32_t>& input_ids,
                               const TextGenerationConfig& cfg);
    SamplingParams sampling_params(const TextGenerationConfig& cfg) const;
    void step_token(std::int32_t token_id, std::int32_t pos, bool read_logits,
                    std::vector<float>& logits);

    std::vector<std::unique_ptr<ITrtModule>> stages_;
    std::unique_ptr<CacheState> state_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<std::uint16_t> embeddings_;
    std::vector<std::int32_t> tid2eid_;
    PipelineConfig config_;
    std::vector<std::uint16_t> hidden_host_;
    std::vector<std::vector<std::int32_t>> hash_host_;
    std::atomic<bool> active_{false};
    std::atomic<bool> poisoned_{false};
};

} // namespace trtmc::deepseek_v4
