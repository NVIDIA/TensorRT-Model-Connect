/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/longcat_image/runtime/conditioning.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <functional>
#include <mutex>

namespace trtmc::longcat_image {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;

class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(const ModuleLoader& load, std::string_view config, const std::vector<char>& tokenizer);
    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::ImagesTextToImageEditRequest& request,
                              internal::ConfigView config) override;

  private:
    std::vector<float> encode(std::string_view prompt, std::vector<float>& vision);
    std::vector<float> denoise(std::vector<float>& latent, std::vector<float>& text,
                               float timestep);
    std::vector<float> decode(std::vector<float>& packed);

    Geometry geometry_{};
    PromptTemplate prompt_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::unique_ptr<ITrtModule> vision_, text_, denoiser_, encoder_, decoder_;
    std::mutex mutex_;
};

} // namespace trtmc::longcat_image
