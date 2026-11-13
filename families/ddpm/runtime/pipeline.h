/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/ddpm/runtime/scheduler.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

namespace trtmc::ddpm {

class Pipeline final : public IImageGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> unet, std::int32_t size, std::vector<float> alphas);
    ImageResult generate_image(const std::string& prompt, const ImageGenerationConfig& config) override;

  private:
    std::unique_ptr<ITrtModule> unet_;
    std::int32_t size_;
    Scheduler scheduler_;
};

} // namespace trtmc::ddpm
