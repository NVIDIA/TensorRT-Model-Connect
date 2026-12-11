/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/ldm_text2im/runtime/scheduler.h"
#include "families/ldm_text2im/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::ldm_text2im {

struct RuntimeConfig {
    std::int32_t context_length{77};
    std::int32_t context_width{1280};
    std::int32_t latent_size{32};
    std::int32_t latent_channels{4};
    std::int32_t image_size{256};
    std::int32_t pad_token_id{0};
    std::int32_t eos_token_id{102};
    float scaling_factor{0.18215F};
    std::int32_t num_train_timesteps{1000};
    std::int32_t steps_offset{0};
    std::vector<float> alphas_cumprod;
};

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> unet,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             RuntimeConfig config);
    const char* task() const noexcept override { return "text_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    std::vector<float> encode(std::string_view text);
    std::unique_ptr<ITrtModule> text_;
    std::unique_ptr<ITrtModule> unet_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
    DdimScheduler scheduler_;
};
} // namespace trtmc::ldm_text2im
