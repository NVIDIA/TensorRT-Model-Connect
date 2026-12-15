/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cohere_asr_v2/runtime/runtime_config.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::cohere_asr_v2 {

void validate_engine_bindings(const ITrtModule& encoder, const ITrtModule& decoder,
                              const RuntimeConfig& config);
void validate_resolved_output_shapes(ITrtModule& encoder, ITrtModule& decoder,
                                     const RuntimeConfig& config);

class CohereAsrV2Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    CohereAsrV2Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                        RuntimeConfig config, std::vector<float> mel_filters);

    const char* task() const noexcept override {
        return internal::ISpeechTranscription::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView options) override;

  private:
    void sync_module(ITrtModule& mod);
    std::vector<std::int32_t> transcribe_chunk(const float* samples, std::size_t num_samples,
                                               const std::vector<std::int32_t>& prompt_ids,
                                               std::int32_t max_output_tokens);

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    RuntimeConfig config_;
    std::vector<float> mel_filters_;
    DeviceTensor cache_k_;
    DeviceTensor cache_v_;
    std::vector<std::int32_t> prompt_positions_;
    std::size_t kv_step_bytes_{0};
    bool stream_unusable_{false};
    std::mutex mutex_;
};

} // namespace trtmc::cohere_asr_v2
