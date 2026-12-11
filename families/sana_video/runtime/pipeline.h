/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/sana_video/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::sana_video {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

struct CacheSpec {
    std::string name;
    std::vector<std::int64_t> shape;
};

struct Geometry {
    std::int64_t height;
    std::int64_t width;
    std::int64_t frames;
    std::int64_t text_length;
    std::int64_t encoder_length;
    std::string instruction;
    std::vector<CacheSpec> caches;

    std::vector<std::int64_t> latent_shape() const;
};

Geometry parse_geometry(std::string_view json);

class FlowScheduler;

class Pipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    Pipeline(ModuleLoader loader, Tokenizer tokenizer, Geometry geometry);
    const char* task() const noexcept override { return internal::ITextToVideo::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override;

  private:
    struct Prompt {
        std::vector<float> embeddings;
        std::vector<float> bias;
    };

    Prompt encode(ITrtModule& encoder, std::string_view input, bool with_instruction) const;
    void validate_plans() const;
    void denoise(std::vector<float>& latents, Prompt& positive, Prompt& negative,
                 FlowScheduler& scheduler, int steps, double guidance) const;
    ImageResult decode(const std::vector<float>& latents) const;

    ModuleLoader load_;
    Tokenizer tokenizer_;
    Geometry geometry_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::sana_video
