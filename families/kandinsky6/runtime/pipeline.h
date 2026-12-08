/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/kandinsky6/runtime/piflow_scheduler.h"
#include "families/kandinsky6/runtime/runtime_config.h"
#include "families/kandinsky6/runtime/tokenizer.h"
#include "families/kandinsky6/runtime/torch_random.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace trtmc::kandinsky6 {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class Kandinsky6Pipeline final : public internal::IModel,
                                 public internal::ITextToAudioVideo,
                                 public internal::IInitialImageTextToAudioVideo {
  public:
    Kandinsky6Pipeline(ModuleLoader loader, QwenBpeTokenizer qwen_tokenizer,
                       ClipBpeTokenizer clip_tokenizer, RuntimeConfig config);

    const char* task() const noexcept override { return config_.task.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override;

    internal::AudioVideoResult run(const internal::TextToAudioVideoRequest& request,
                                   internal::ConfigView config) override;

    internal::AudioVideoResult run(const internal::InitialImageTextToAudioVideoRequest& request,
                                   internal::ConfigView config) override;

  private:
    struct PromptConditioning {
        std::vector<std::uint16_t> prompt_embeds_bf16;
        std::vector<std::uint16_t> pooled_embeds_bf16;
        std::vector<float> text_key_mask_f32;
    };

    void validate_engines() const;
    PromptConditioning encode_prompt(std::string_view prompt) const;
    std::vector<std::uint16_t> encode_initial_image(const internal::ImageView& image,
                                                    TorchCpuGenerator& rng) const;
    internal::AudioVideoResult execute(std::string_view prompt,
                                       std::optional<internal::ImageView> initial_image,
                                       internal::ConfigView config);

    ModuleLoader loader_;
    QwenBpeTokenizer qwen_tokenizer_;
    ClipBpeTokenizer clip_tokenizer_;
    RuntimeConfig config_;
    PiflowScheduler video_scheduler_;
    PiflowScheduler audio_scheduler_;
    std::vector<internal::ConfigField> fields_;
    mutable std::mutex mutex_;
};

} // namespace trtmc::kandinsky6
