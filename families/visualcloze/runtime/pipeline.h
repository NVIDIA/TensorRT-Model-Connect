/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/visualcloze/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
namespace trtmc::visualcloze {
using EngineLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;
struct ScheduleStep {
    float time{}, delta{};
};
struct RuntimeConfig {
    int height{}, width{}, text_tokens{}, clip_eos{}, clip_pad{}, eos{}, pad{};
    float vae_scale{}, vae_shift{};
    std::vector<std::vector<ScheduleStep>> schedules;
};
class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(EngineLoader, std::unique_ptr<ITokenizer>, std::unique_ptr<ITokenizer>, RuntimeConfig);
    const char* task() const noexcept override { return "images_text_to_image_edit"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::ImagesTextToImageEditRequest&,
                              internal::ConfigView) override;

  private:
    EngineLoader loader_;
    std::unique_ptr<ITokenizer> clip_, text_;
    RuntimeConfig config_;
};
} // namespace trtmc::visualcloze
