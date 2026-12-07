/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>
#include <mutex>

namespace trtmc::pe_audio {
class Pipeline final : public IAudioFeatureExtractor {
  public:
    explicit Pipeline(std::unique_ptr<ITrtModule> engine);
    std::size_t max_input_samples() const noexcept override { return kInputSamples; }
    AudioFeatureResult extract(const AudioFeatureRequest& request) override;

  private:
    static constexpr std::size_t kInputSamples = 96000;
    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;
};
} // namespace trtmc::pe_audio
