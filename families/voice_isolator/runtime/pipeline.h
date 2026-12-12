/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>

namespace trtmc::voice_isolator {
class Pipeline final : public internal::IModel, public internal::IAudioToAudio {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> module);
    const char* task() const noexcept override { return internal::IAudioToAudio::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::AudioToAudioRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> module_;
    std::mutex mutex_;
};
} // namespace trtmc::voice_isolator
