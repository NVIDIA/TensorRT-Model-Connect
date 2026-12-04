/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/ernie_image/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::ernie_image {
class Pipeline final : public IImageGeneration,
                       public internal::IModel,
                       public internal::ITextToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> dit,
             std::unique_ptr<ITrtModule> decoder, Tokenizer tokenizer);
    ImageResult generate_image(const std::string& prompt,
                               const ImageGenerationConfig& config) override;
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> text_, dit_, decoder_;
    Tokenizer tokenizer_;
};
} // namespace trtmc::ernie_image
