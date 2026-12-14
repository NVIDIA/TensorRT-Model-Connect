/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::sew {
struct RuntimeConfig {
    int32_t input_samples, sample_rate, frames, width;
    uint64_t frame_stride_samples;
    double first_frame_center_samples;
};
class Pipeline final : public internal::IModel, public internal::IAudioToFrameFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config);
    const char* task() const noexcept override { return "audio_to_frame_features"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioFrameFeaturesResult run(const internal::AudioToFrameFeaturesRequest&,
                                           internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};
} // namespace trtmc::sew
