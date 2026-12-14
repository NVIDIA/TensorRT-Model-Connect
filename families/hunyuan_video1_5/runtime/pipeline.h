/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/hunyuan_video1_5/runtime/sampling.h"
#include "families/hunyuan_video1_5/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace trtmc::hunyuan_video1_5 {

struct RuntimeConfig {
    std::int64_t height;
    std::int64_t width;
    std::int64_t num_frames;
    std::int64_t spatial_factor;
    std::int64_t temporal_factor;
    std::int64_t latent_channels;
    std::int64_t text_tokens;
    std::int64_t text_width;
    std::int64_t glyph_tokens;
    std::int64_t glyph_width;
    float scheduler_shift;
    float train_timesteps;
    GuidanceConfig guider;
};

RuntimeConfig parse_runtime_config(const nlohmann::json& values);

struct Engines {
    std::unique_ptr<ITrtModule> text, glyph, denoiser, vae;
};

class Pipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    Pipeline(Engines engines, RuntimeConfig config, Tokenizer tokenizer);
    const char* task() const noexcept override { return internal::ITextToVideo::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView values) override;

  private:
    struct Condition {
        std::vector<float> text, glyph, text_mask, glyph_mask;
    };

    Condition encode(std::string_view prompt);
    std::vector<float> predict(std::vector<float>& latent, Condition& condition, float time);

    Engines engines_;
    RuntimeConfig config_;
    Tokenizer tokenizer_;
    std::vector<internal::ConfigField> fields_;
    std::vector<std::int64_t> latent_shape_;
    std::mutex mutex_;
};

} // namespace trtmc::hunyuan_video1_5
