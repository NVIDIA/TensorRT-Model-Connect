/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/cogview3_plus/runtime/scheduler.h"
#include "families/cogview3_plus/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
namespace trtmc::cogview3_plus {
struct RuntimeConfig {
    int height{}, width{}, latent_channels{}, latent_side{}, text_tokens{}, text_width{},
        eos_token_id{}, pad_token_id{};
    std::vector<std::vector<ScheduleStep>> schedules;
};
class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>,
             std::unique_ptr<ITokenizer>, RuntimeConfig);
    const char* task() const noexcept override { return "text_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> text_, denoiser_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::cogview3_plus
