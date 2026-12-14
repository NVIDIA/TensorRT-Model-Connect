/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/granite4_vision/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::granite4_vision {
struct Config {
    int capacity{512}, hidden_size{2560}, vocab_size{100352}, image_token_id{100266},
        eos_token_id{100257};
    std::string primary_task{"images_text_to_text"};
    std::vector<int> feature_layers;
    std::vector<float> mean, standard_deviation;
};
class Pipeline final : public IVisionLanguageGeneration,
                       public internal::IModel,
                       public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Tokenizer, Config);
    const char* task() const noexcept override { return config_.primary_task.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult generate(const std::string&, const float*, std::int32_t, std::int32_t,
                        const TextGenerationConfig& = {}) override;

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config config_;
};
} // namespace trtmc::granite4_vision
