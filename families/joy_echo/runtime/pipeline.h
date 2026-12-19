/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "families/joy_echo/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <memory>
namespace trtmc::joy_echo {
using EngineLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;
class Pipeline final : public internal::IModel, public internal::ITextToAudioVideo {
  public:
    Pipeline(EngineLoader, std::unique_ptr<ITokenizer>);
    const char* task() const noexcept override { return "text_to_audio_video"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioVideoResult run(const internal::TextToAudioVideoRequest&,
                                   internal::ConfigView) override;

  private:
    EngineLoader loader_;
    std::unique_ptr<ITokenizer> tokenizer_;
};
} // namespace trtmc::joy_echo
