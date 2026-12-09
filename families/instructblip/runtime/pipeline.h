/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/instructblip/runtime/image_preprocess.h"
#include "families/instructblip/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>

namespace trtmc::instructblip {

struct Config {
    InstructBlipPreprocessConfig preprocessing;
    std::int32_t source_capacity{0}, qformer_capacity{0}, decoder_capacity{0};
    std::int32_t num_queries{0}, num_layers{0}, kv_width{0}, vocab_size{0};
    std::int32_t decoder_start_token_id{0}, eos_token_id{1}, pad_token_id{0};
};

class ImageTrace {
  public:
    virtual ~ImageTrace() = default;
    virtual TextResult generate_with_pixels(const std::string&, const float*, std::int32_t,
                                            std::int32_t, const TextGenerationConfig&,
                                            std::vector<float>&) = 0;
};

class Pipeline final : public internal::IModel,
                       public internal::IImagesTextToText,
                       public ImageTrace {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> text, std::unique_ptr<ITokenizer> instruction,
             Config config);
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult generate_with_pixels(const std::string&, const float*, std::int32_t, std::int32_t,
                                    const TextGenerationConfig&, std::vector<float>&) override;

  private:
    TextResult generate_impl(const std::string&, const float*, std::int32_t, std::int32_t,
                             const TextGenerationConfig&, std::vector<float>*);
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::unique_ptr<ITokenizer> text_, instruction_;
    Config config_;
};

} // namespace trtmc::instructblip
