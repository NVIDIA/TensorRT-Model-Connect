/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/hunyuandit/runtime/t5_tokenizer.h"
#include "families/hunyuandit/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::hunyuandit {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(const ModuleLoader& load, std::unique_ptr<ITokenizer> bert_tokenizer,
             T5Tokenizer t5_tokenizer);

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    struct Encoded {
        std::vector<float> bert;
        std::vector<float> t5;
        std::vector<std::int32_t> mask;
    };

    Encoded encode(const std::string& text);
    std::vector<float> denoise(std::vector<float>& latents, Encoded& text, std::int32_t timestep);
    std::vector<float> denoise_cfg(std::vector<float>& latents, Encoded& batched_text,
                                   std::int32_t timestep);
    internal::ImageResult decode(std::vector<float>& latents);

    std::unique_ptr<ITokenizer> bert_tokenizer_;
    T5Tokenizer t5_tokenizer_;
    std::unique_ptr<ITrtModule> bert_;
    std::unique_ptr<ITrtModule> t5_;
    std::unique_ptr<ITrtModule> transformer_;
    std::unique_ptr<ITrtModule> vae_;
    bool batched_cfg_{false};
    std::mutex mutex_;
};

} // namespace trtmc::hunyuandit
