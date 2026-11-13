/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <unordered_map>
namespace trtmc::fastspeech2_conformer {
struct RuntimeConfig {
    std::unordered_map<std::string, std::vector<int32_t>> lexicon;
    std::unordered_map<std::string, int32_t> punctuation;
    int eos_token_id{}, max_tokens{}, max_frames{}, sample_rate{};
};
std::vector<int32_t> phonemize(std::string_view, const RuntimeConfig&);
std::vector<float> expand_durations(const std::vector<float>&, std::vector<int32_t>, size_t);
class Pipeline final : public internal::IModel, public internal::ITextToSpeech {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>,
             RuntimeConfig);
    const char* task() const noexcept override { return "text_to_speech"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> acoustic_, decoder_, vocoder_;
    RuntimeConfig config_;
};
} // namespace trtmc::fastspeech2_conformer
