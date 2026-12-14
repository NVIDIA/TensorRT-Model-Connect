/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cogvideo/runtime/runtime_config.h"
#include "families/cogvideo/runtime/scheduler.h"
#include "families/cogvideo/runtime/t5_tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::cogvideo {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string& section)>;

class CogVideoPipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    CogVideoPipeline(ModuleLoader loader, T5Tokenizer tokenizer, RuntimeConfig config);

    const char* task() const noexcept override { return internal::ITextToVideo::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override;

  private:
    struct Settings {
        std::string negative_prompt;
        std::int32_t num_steps{50};
        double guidance_scale{6.0};
        bool use_dynamic_cfg{false};
        std::uint32_t seed{0};
        double fps{8.0};
    };

    Settings resolve(internal::ConfigView config) const;
    void validate_engines() const;
    std::pair<std::vector<float>, std::vector<float>>
    encode_prompts(std::string_view prompt, const Settings& settings, bool do_cfg) const;
    std::vector<float> denoise(std::vector<float> latents, const std::vector<float>& prompt_embeds,
                               const std::vector<float>& negative_embeds, const Settings& settings,
                               bool do_cfg) const;
    ImageResult decode_latents(const std::vector<float>& latents) const;

    ModuleLoader loader_;
    T5Tokenizer tokenizer_;
    RuntimeConfig config_;
    CogVideoXDDIMScheduler scheduler_;
    std::vector<internal::ConfigField> fields_;
    mutable std::mutex mutex_;
};

} // namespace trtmc::cogvideo
