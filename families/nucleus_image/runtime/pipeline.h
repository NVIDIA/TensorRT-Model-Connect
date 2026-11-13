/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/nucleus_image/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
namespace trtmc::nucleus_image {
using EngineLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;
struct ScheduleStep {
    float time{}, delta{};
};
struct RuntimeConfig {
    int height{}, width{}, latent_channels{}, latent_side{}, text_tokens{}, text_width{},
        pad_token_id{};
    std::string prompt_prefix, prompt_suffix;
    std::vector<std::vector<ScheduleStep>> schedules;
};
class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(EngineLoader, std::unique_ptr<ITokenizer>, RuntimeConfig);
    const char* task() const noexcept override { return "text_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    EngineLoader engine_loader_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::nucleus_image
