/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/kandinsky5/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
namespace trtmc::kandinsky5 {
struct ScheduleStep {
    float time{}, delta{};
};
struct RuntimeConfig {
    int height{}, width{}, latent_channels{}, latent_side{}, text_tokens{}, text_width{},
        pad_token_id{};
    std::string prompt_prefix, prompt_suffix;
    int clip_eos_token_id{}, clip_pad_token_id{};
    std::vector<std::vector<ScheduleStep>> schedules;
};
class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>,
             std::unique_ptr<ITrtModule>, std::unique_ptr<ITokenizer>, std::unique_ptr<ITokenizer>,
             RuntimeConfig);
    const char* task() const noexcept override { return "text_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> text_, clip_, denoiser_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_, clip_tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::kandinsky5
