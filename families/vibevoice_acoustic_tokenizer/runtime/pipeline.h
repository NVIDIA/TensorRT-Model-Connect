/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <vector>

namespace trtmc::vibevoice_acoustic_tokenizer {

class Pipeline final : public internal::IModel, public internal::IAudioToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder);

    const char* task() const noexcept override { return internal::IAudioToAudio::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::AudioToAudioRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
};

} // namespace trtmc::vibevoice_acoustic_tokenizer
