/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::voice_isolator {
class Pipeline final : public ISpeechToSpeech {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> module);
    AudioResult speak(const float* audio, std::int32_t samples,
                      const SpeechToSpeechConfig& config = {},
                      std::int32_t sample_rate = 0) override;

  private:
    std::unique_ptr<ITrtModule> module_;
    std::mutex mutex_;
};
} // namespace trtmc::voice_isolator
