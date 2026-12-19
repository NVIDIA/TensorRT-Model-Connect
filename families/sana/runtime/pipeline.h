/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/sana/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::sana {
struct RuntimeConfig {
    int32_t context_length{300}, encoder_length{506}, pad_token_id{0}, bos_token_id{2};
    std::string instruction;
    float scaling_factor{0.41407F}, timestep_scale{1};
};
class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> denoiser,
             std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITokenizer> tokenizer,
             RuntimeConfig config);
    const char* task() const noexcept override { return "text_to_image"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    struct Conditioning {
        std::vector<float> values;
        std::vector<int32_t> mask;
    };
    Conditioning encode(std::string_view prompt, bool conditional);
    std::unique_ptr<ITrtModule> text_, denoiser_, decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
};
} // namespace trtmc::sana
