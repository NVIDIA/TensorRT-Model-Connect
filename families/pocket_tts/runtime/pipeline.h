/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/pocket_tts/runtime/geometry.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>
#include <sentencepiece_processor.h>

namespace trtmc::pocket_tts {

struct Assets {
    std::vector<float> text_embedding, voice_embedding, bos_embedding;
    std::int64_t max_sequence, max_frames;
};

class Pipeline final : public internal::IModel, public internal::ITextToSpeech {
  public:
    Pipeline(std::unique_ptr<ITrtModule> backbone, std::unique_ptr<ITrtModule> flow,
             std::unique_ptr<ITrtModule> codec, Assets assets, const std::string& tokenizer_model);
    const char* task() const noexcept override { return internal::ITextToSpeech::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> backbone_, flow_, codec_;
    Assets assets_;
    sentencepiece::SentencePieceProcessor tokenizer_;
    std::mutex mutex_;
};

} // namespace trtmc::pocket_tts
