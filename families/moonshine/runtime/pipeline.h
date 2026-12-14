/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/moonshine/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::moonshine {

struct Config {
    std::int32_t vocab_size{0};
    std::int32_t num_layers{0};
    std::int32_t hidden_size{0};
    std::int32_t max_sequence_length{0};
    std::int32_t max_samples{0};
    std::int32_t encoder_frames{0};
    std::int32_t sample_rate{16000};
    std::int32_t decoder_start_token_id{1};
    std::int32_t eos_token_id{2};
};

class Pipeline final : public ITranscription,
                       public ITranscriptionDefaults,
                       public internal::IModel,
                       public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, Config config);
    using ITranscription::transcribe;
    TextResult transcribe(const float* audio_samples, std::int32_t num_samples,
                          const TranscriptionConfig& config) override;
    std::int32_t default_max_output_tokens() const noexcept override;

    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::SpeechTranscriptionRequest&, internal::ConfigView) override;

  private:
    std::mutex transcription_mutex_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config config_;
};

} // namespace trtmc::moonshine
