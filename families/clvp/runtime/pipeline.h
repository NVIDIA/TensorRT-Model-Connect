/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/clvp/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <mutex>

namespace trtmc::clvp {
struct DdimStep {
    std::int32_t step;
    double alpha;
    double previous_alpha;
};

struct Assets {
    Tokenizer tokenizer;
    std::vector<float> voice;
    std::vector<float> diffusion_voice;
    std::vector<DdimStep> schedule;
    std::size_t max_text;
    std::size_t max_codes;
};

struct Engines {
    std::unique_ptr<ITrtModule> decoder;
    std::unique_ptr<ITrtModule> scorer;
    std::unique_ptr<ITrtModule> conditioner;
    std::unique_ptr<ITrtModule> denoiser;
    std::unique_ptr<ITrtModule> vocoder;
};

class Pipeline final : public internal::IModel, public internal::ITextToSpeech {
  public:
    Pipeline(Engines engines, Assets assets);
    const char* task() const noexcept override { return "text_to_speech"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;

  private:
    Engines engines_;
    Assets assets_;
    std::mutex inference_lock_;
};
} // namespace trtmc::clvp
