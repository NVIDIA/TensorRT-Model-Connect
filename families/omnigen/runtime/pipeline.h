/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/omnigen/runtime/conditioning.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <mutex>

namespace trtmc::omnigen {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;

class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(const ModuleLoader&, std::string_view config, std::string_view tokenizer);
    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::ImagesTextToImageEditRequest&,
                              internal::ConfigView) override;

  private:
    std::vector<float> denoise(std::vector<float>& latent, std::vector<float>& source,
                               Condition& conditioning, std::vector<float>& cosine,
                               std::vector<float>& sine, std::array<float, 256>& time);
    std::vector<float> preprocess(const internal::ImageView& image) const;
    std::vector<float> decode(std::vector<float>& latent);

    Tokenizer tokenizer_;
    int height_{};
    int width_{};
    int image_tokens_{};
    int prefix_{};
    int sequence_{};
    RopeFactors rope_{};
    std::unique_ptr<ITrtModule> denoiser_, encoder_, decoder_;
    std::mutex mutex_;
};

} // namespace trtmc::omnigen
