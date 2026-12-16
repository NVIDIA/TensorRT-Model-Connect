/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/motif_video/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
namespace trtmc::motif_video {
struct ScheduleStep {
    float time{}, delta{};
};
struct RuntimeConfig {
    int height{}, width{}, latent_channels{}, latent_side{}, text_tokens{}, text_width{},
        pad_token_id{};
    std::string prompt_prefix, prompt_suffix;
    std::vector<std::vector<ScheduleStep>> schedules;
};
class Pipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>,
             std::unique_ptr<ITokenizer>, RuntimeConfig);
    const char* task() const noexcept override { return "text_to_video"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> text_, denoiser_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::motif_video
