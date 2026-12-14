/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/chrono_sdnq/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
namespace trtmc::chrono_sdnq {
using EngineLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;
struct Schedule {
    std::vector<float> time, sigma;
};
struct RuntimeConfig {
    int height{}, width{}, frames{}, text_tokens{}, eos{}, pad{};
    std::vector<float> image_mean, image_std;
    std::vector<Schedule> schedules;
};
class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(EngineLoader, std::unique_ptr<ITokenizer>, RuntimeConfig);
    const char* task() const noexcept override { return "images_text_to_image_edit"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::ImagesTextToImageEditRequest&,
                              internal::ConfigView) override;

  private:
    EngineLoader loader_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::chrono_sdnq
