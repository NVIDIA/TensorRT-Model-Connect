/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/pe_audio_video/runtime/tokenizer.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::pe_audio_video {
using Modules = std::array<std::unique_ptr<ITrtModule>, 5>;
class Pipeline final : public IAudioVideoTextEmbedding {
  public:
    Pipeline(Modules, Tokenizer);
    EmbeddingResult embed_text(const std::string&) override;
    AudioVideoEmbeddingAudioProfile audio_profile() const noexcept override {
        return kAudioProfile;
    }
    EmbeddingResult embed_audio_video(Span<const float>, std::int32_t,
                                      Span<const VideoFrameView>) override;

  private:
    static constexpr AudioVideoEmbeddingAudioProfile kAudioProfile{96000, 48000};
    std::mutex execution_mutex_;
    Modules modules_;
    Tokenizer tokenizer_;
};
} // namespace trtmc::pe_audio_video
