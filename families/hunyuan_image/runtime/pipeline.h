/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/hunyuan_image/runtime/sampling.h"
#include "families/hunyuan_image/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>

namespace trtmc::hunyuan_image {

struct RuntimeConfig {
    std::int64_t height, width, factor, latent_channels, text_tokens, text_width, glyph_width;
    float scheduler_shift, train_timesteps;
    GuidanceConfig guider, ocr_guider;
};

struct Engines {
    std::unique_ptr<ITrtModule> text, glyph, denoiser, vae;
};

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(Engines engines, RuntimeConfig config, Tokenizer tokenizer);
    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest& request,
                    internal::ConfigView values) override;

  private:
    struct Condition {
        std::vector<float> text, glyph, text_mask, glyph_mask;
        bool use_glyph;
    };

    Condition encode(std::string_view prompt);
    std::vector<float> predict(std::vector<float>& latent, Condition& condition, float time);

    Engines engines_;
    RuntimeConfig config_;
    Tokenizer tokenizer_;
    std::vector<internal::ConfigField> fields_;
    std::vector<std::int64_t> latent_shape_;
    std::mutex mutex_;
};

} // namespace trtmc::hunyuan_image
