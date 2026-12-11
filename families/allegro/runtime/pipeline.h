/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/allegro/runtime/request_config.h"
#include "families/allegro/runtime/t5_tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_backend.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::allegro {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string& section)>;

class AllegroPipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    AllegroPipeline(ModuleLoader loader, T5Tokenizer tokenizer, Geometry geometry);

    const char* task() const noexcept override { return internal::ITextToVideo::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override;

  private:
    struct Conditioning {
        std::vector<float> embedding;
        std::vector<float> encoder_bias;
    };

    Conditioning condition(ITrtModule& encoder, std::string_view prompt) const;
    ImageResult decode(const std::vector<float>& latents) const;

    ModuleLoader loader_;
    T5Tokenizer tokenizer_;
    Geometry geometry_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::allegro
