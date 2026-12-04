/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/llava_next_video/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::llava_next_video {
struct Config {
    int hidden_size{4096}, vocab_size{32064};
    bool indexed_video_positions{true};
    std::vector<float> mean, standard_deviation;
};
class Pipeline final : public IVideoLanguageGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Tokenizer, Config);
    TextResult generate_video(const std::string&, Span<const VideoFrameView>,
                              const TextGenerationConfig& = {}) override;

  private:
    std::mutex generation_mutex_;
    std::unique_ptr<ITrtModule> vision_, text_;
    Tokenizer tokenizer_;
    Config c_;
};
} // namespace trtmc::llava_next_video
