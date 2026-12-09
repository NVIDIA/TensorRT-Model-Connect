/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/dit/runtime/config_loader.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::dit {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(RuntimeMetadata metadata, const ModuleLoader& load);

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    std::vector<float> predict_epsilon(const std::vector<float>& latents, std::int32_t timestep,
                                       std::int32_t class_label);
    internal::ImageResult decode_latents(std::vector<float>& latents);

    RuntimeMetadata meta_;
    std::array<internal::ConfigField, 6> fields_;
    std::unique_ptr<ITrtModule> transformer_;
    std::unique_ptr<ITrtModule> vae_;
    std::mutex mutex_;
};

} // namespace trtmc::dit
