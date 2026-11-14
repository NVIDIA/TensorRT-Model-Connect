/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/hunyuan_video/runtime/bpe.h"
#include "families/hunyuan_video/runtime/clip.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::hunyuan_video {
using Modules = std::array<std::unique_ptr<ITrtModule>, 5>;
using Schedules = std::map<int, std::vector<std::array<float, 2>>>;
class Pipeline final : public IImageGeneration {
  public:
    Pipeline(Modules, BpeTokenizer, ClipTokenizer, Schedules, std::vector<float>,
             std::vector<float>);
    ImageResult generate_image(const std::string&, const ImageGenerationConfig& = {}) override;

  private:
    struct Tokens {
        std::vector<std::int32_t> llama, clip;
    };
    struct Conditioning {
        std::vector<float> text, mask, pooled;
    };
    Tokens tokenize(const std::string&) const;
    Conditioning condition(const Tokens&);
    Modules modules_;
    BpeTokenizer llama_;
    ClipTokenizer clip_;
    Schedules schedules_;
    std::vector<float> time_exponents_, rope_exponents_;
};
} // namespace trtmc::hunyuan_video
