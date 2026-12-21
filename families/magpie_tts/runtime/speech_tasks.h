/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/speech.h"

namespace trtmc {

class MagpieSpeechTasks final : public internal::ITextToSpeech,
                                public internal::IStreamingTextToSpeech {
  public:
    MagpieSpeechTasks(IAudioGeneration& audio, IStreamingAudioGeneration& stream, uint32_t rate,
                      bool distributed)
        : audio_(audio), stream_(stream), rate_(rate), distributed_(distributed) {}
    std::vector<internal::TaskInstance> bindings();
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;
    internal::StreamingAudioSummary run(const internal::TextToSpeechRequest&, internal::ConfigView,
                                        const internal::AudioChunkSink&) override;

  private:
    IAudioGeneration& audio_;
    IStreamingAudioGeneration& stream_;
    uint32_t rate_;
    bool distributed_;
};
} // namespace trtmc
