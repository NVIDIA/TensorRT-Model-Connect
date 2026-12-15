/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/moss_image/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::moss_image {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(const ModuleLoader& load, Qwen3BpeTokenizer tokenizer);

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    struct Encoded {
        std::vector<float> embeddings;
        int64_t length{0};
    };

    Encoded encode(std::string_view prompt);
    std::vector<float> denoise(std::vector<float>& latents, Encoded& text, std::vector<float>& rope,
                               std::vector<float>& sinusoid, bool skip_layer_22);
    internal::ImageResult decode(std::vector<float>& latents);

    Qwen3BpeTokenizer tokenizer_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> transformer_;
    std::unique_ptr<ITrtModule> vae_;
    std::mutex mutex_;
};

} // namespace trtmc::moss_image
