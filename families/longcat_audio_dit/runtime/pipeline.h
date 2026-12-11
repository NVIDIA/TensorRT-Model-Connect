/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/longcat_audio_dit/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::longcat_audio_dit {
struct Schedule {
    std::vector<float> time, delta;
};
struct RuntimeConfig {
    int32_t latent_frames{11}, latent_dim{64}, sample_rate{24000}, output_samples{22528},
        max_text_length{512}, eos_token_id{1};
    std::vector<Schedule> schedules;
};
class Pipeline final : public internal::IModel, public internal::ITextToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> denoiser,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             RuntimeConfig config);
    const char* task() const noexcept override { return "text_to_audio"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToAudioRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> text_, denoiser_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::longcat_audio_dit
