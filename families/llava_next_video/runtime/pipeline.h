/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/llava_next_video/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <mutex>
namespace trtmc::llava_next_video {
struct Config {
    int hidden_size{4096}, vocab_size{32064};
    bool indexed_video_positions{true};
    std::vector<float> mean, standard_deviation;
};
class Pipeline final : public internal::IModel, public internal::IVideoTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Tokenizer, Config);
    const char* task() const noexcept override { return internal::IVideoTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::VideoTextToTextRequest& request,
                   internal::ConfigView config) override;

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config c_;
};
} // namespace trtmc::llava_next_video
