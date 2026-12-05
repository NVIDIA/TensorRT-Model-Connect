/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/higgs_audio_v2/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::higgs_audio_v2 {
struct Codes {
    std::vector<std::int32_t> values;
    std::int32_t frames{0};
};
class Pipeline final : public IAudioGeneration,
                       public internal::IModel,
                       public internal::ITextToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITrtModule> codec, Tokenizer);
    AudioResult generate_audio(const std::string&, const AudioGenerationConfig& = {}) override;
    Codes generate_codes(const std::string&, const AudioGenerationConfig& = {});
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToAudioRequest&, internal::ConfigView) override;

  private:
    Codes generate_codes_locked(const std::string&, const AudioGenerationConfig&);
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> decoder_, codec_;
    Tokenizer tokenizer_;
};
} // namespace trtmc::higgs_audio_v2
