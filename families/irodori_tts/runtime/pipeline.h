/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/irodori_tts/runtime/geometry.h"
#include "families/irodori_tts/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace trtmc::irodori_tts {

struct Engines {
    std::unique_ptr<ITrtModule> text_encoder;
    std::unique_ptr<ITrtModule> caption_encoder;
    std::unique_ptr<ITrtModule> duration_predictor;
    std::unique_ptr<ITrtModule> context_proj;
    std::unique_ptr<ITrtModule> dit;
    std::unique_ptr<ITrtModule> dacvae_decoder;
};

struct Assets {
    RuntimeConfig config;
    std::vector<std::int8_t> bracket_codes;
    DurationUnitHead unit_head;
    UnigramTokenizer tokenizer;
};

class Pipeline final : public internal::IModel, public internal::ITextToSpeech {
  public:
    Pipeline(Engines engines, Assets assets);
    const char* task() const noexcept override { return internal::ITextToSpeech::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;

  private:
    Engines engines_;
    Assets assets_;
    std::mutex mutex_;
};

} // namespace trtmc::irodori_tts
