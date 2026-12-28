/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// RecurrentPipeline: RWKV-owned recurrent text pipeline.
// Uses RwkvInferenceState for recurrent state ownership.

#include "families/rwkv/runtime/continuation.h"
#include "families/rwkv/runtime/inference_state.h"
#include "families/rwkv/runtime/sampler.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trtmc {

class RecurrentPipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    RecurrentPipeline(std::unique_ptr<ITrtModule> decoder,
                      std::unique_ptr<RwkvInferenceState> state, RecurrentGenConfig config,
                      cudaStream_t stream, const char* name, std::shared_ptr<ITokenizer> tokenizer,
                      std::string model_id_str = "", std::unique_ptr<ITrtModule> prefill = nullptr);

    const char* task() const noexcept override { return ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, rwkv::continuation_fields())};
    }
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView config) override;

  private:
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<RwkvInferenceState> state_;
    // Multi-row prefill engine of a split bundle; decode stays on decoder_.
    std::unique_ptr<ITrtModule> prefill_;
    int32_t prefill_rows_{0};
    RecurrentGenConfig config_;
    cudaStream_t stream_;
    const char* name_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;

    void run_step(int32_t token_id, std::vector<float>& logits);
    // Feed the prompt to prefill_ in chunks of up to prefill_rows_ tokens and
    // return the logits of the last token.
    void run_prefill_chunks(const std::vector<int32_t>& input_ids, std::vector<float>& logits);

    void report_timing(double prefill_ms, double decode_ms, double total_ms, int prefill_tokens,
                       int decode_steps);

    // Cached logits output metadata (resolved once, reused every step)
    void* logits_device_ptr_{nullptr};
    std::size_t logits_numel_{0};

    // Per-step profiling accumulators
    double prof_prepare_ms_{0};
    double prof_forward_ms_{0};
    double prof_logits_copy_ms_{0};
    double prof_advance_ms_{0};
    int prof_steps_{0};
};

} // namespace trtmc
