/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/lumina/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::lumina {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(const ModuleLoader& load, LuminaBpeTokenizer tokenizer);

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    struct Encoded {
        std::vector<float> embeddings;
        std::vector<float> mask;
        std::size_t count{0};
    };

    Encoded encode(std::string_view text, bool positive, std::size_t limit);
    std::vector<float> denoise(std::vector<float>& latents, Encoded& text, float timestep);
    internal::ImageResult decode(std::vector<float>& latents);

    LuminaBpeTokenizer tokenizer_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> transformer_;
    std::unique_ptr<ITrtModule> vae_;
    std::mutex mutex_;
};

} // namespace trtmc::lumina
