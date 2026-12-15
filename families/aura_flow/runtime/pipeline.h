/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/aura_flow/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string_view>

namespace trtmc::aura_flow {

struct Dimensions {
    std::int64_t height;
    std::int64_t width;
    std::int64_t text_length;
    std::int64_t context_width;
    std::int64_t vocabulary;
    std::int64_t latent_channels;
    std::int64_t latent_height;
    std::int64_t latent_width;
    double shift;
};

Dimensions parse_dimensions(std::string_view json);
using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(const ModuleLoader& load, Tokenizer tokenizer, Dimensions dimensions);

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest& request,
                              internal::ConfigView config) override;

  private:
    std::vector<float> encode(TokenizedPrompt& prompt);
    std::vector<float> denoise(std::vector<float>& latent, std::vector<float>& embedding,
                               float timestep);
    std::vector<float> denoise_cfg(std::vector<float>& latent,
                                   std::vector<float>& batched_embedding, float timestep);
    internal::ImageResult decode(std::vector<float>& latent);

    Dimensions dims_;
    std::vector<std::int64_t> latent_shape_;
    std::vector<std::int64_t> embedding_shape_;
    std::size_t latent_elements_;
    Tokenizer tokenizer_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> denoiser_;
    std::unique_ptr<ITrtModule> decoder_;
    bool batched_cfg_{false};
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::aura_flow
