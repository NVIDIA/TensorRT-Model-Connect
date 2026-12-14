/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::uvdoc {
class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, int32_t height, int32_t width);
    const char* task() const noexcept override { return "images_text_to_image_edit"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::ImagesTextToImageEditRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    int32_t grid_height_, grid_width_;
};
} // namespace trtmc::uvdoc
