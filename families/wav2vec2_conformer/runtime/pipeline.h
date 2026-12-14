/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::wav2vec2_conformer {

struct Config {
    std::vector<std::string> labels;
    std::int32_t blank_id{0};
    std::int32_t max_frames{0};
    std::int32_t min_samples{0};
    std::int32_t max_samples{0};
    std::int32_t sample_rate{16000};
};

class Pipeline final : public ITranscription, public ITranscriptionDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule> module, Config config);
    TextResult transcribe(const float* audio_samples, std::int32_t num_samples,
                          const TranscriptionConfig& config) override;

    using ITranscription::transcribe;
    std::int32_t default_max_output_tokens() const noexcept override;

  private:
    std::unique_ptr<ITrtModule> module_;
    Config config_;
};

} // namespace trtmc::wav2vec2_conformer
