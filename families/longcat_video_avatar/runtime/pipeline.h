/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/longcat_video_avatar/runtime/runtime_config.h"
#include "families/longcat_video_avatar/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::longcat_video_avatar {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string&)>;

class LongCatVideoAvatarPipeline final : public internal::IModel,
                                         public internal::IAudioImageTextToVideo {
  public:
    LongCatVideoAvatarPipeline(ModuleLoader loader, BundleReader reader,
                               Umt5UnigramTokenizer tokenizer, std::vector<float> mel_filters,
                               RuntimeConfig config);

    const char* task() const noexcept override { return cfg_.task.c_str(); }

    void validate_all_plans();

    std::vector<internal::TaskInstance> task_bindings() override;

    internal::VideoResult run(const internal::AudioImageTextToVideoRequest& req,
                              internal::ConfigView config) override;

  private:
    std::vector<std::uint16_t>
    gather_umt5_embeddings(const std::vector<std::int32_t>& token_ids) const;

    std::vector<std::uint16_t> encode_prompt(const TokenizedPrompt& tok);

    std::vector<float> encode_audio(const std::vector<float>& speech);

    std::vector<float> encode_first_frame(const std::vector<float>& img_chw);

    void run_dit_denoising(std::vector<float>& latents,
                           const std::vector<std::uint16_t>& prompt_embeds_bf16,
                           const std::vector<float>& prompt_mask,
                           const std::vector<float>& full_audio_emb,
                           std::int32_t total_video_frames, std::int32_t num_steps);

    std::vector<float> decode_video_f32(const std::vector<float>& latents);

    ModuleLoader loader_;
    BundleReader reader_;
    Umt5UnigramTokenizer tokenizer_;
    std::vector<float> mel_filters_;
    RuntimeConfig cfg_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mu_;
};

} // namespace trtmc::longcat_video_avatar
