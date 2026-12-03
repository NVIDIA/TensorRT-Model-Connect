/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc::neucodec {
struct Profile {
    std::int64_t frames{50};
    std::int32_t vocabulary{65536};
};

class Pipeline final : public internal::IModel, public internal::IAudioCodebookTokensToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, Profile profile);
    const char* task() const noexcept override { return "audio_codebook_tokens_to_audio"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::AudioCodebookTokensToAudioRequest&,
                              internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> decoder_;
    Profile profile_;
};
} // namespace trtmc::neucodec
