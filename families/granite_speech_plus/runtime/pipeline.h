/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/granite_speech_plus/runtime/mel.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
namespace trtmc::granite_speech_plus {
struct Config {
    MelConfig mel;
    std::vector<std::vector<std::uint8_t>> tokens;
    std::vector<std::int32_t> prompt_ids;
    int hidden_size{2048}, vocab_size{100353}, audio_token_id{100352}, eos_token_id{100257};
};
std::string decode_tokens(const std::vector<std::int32_t>&, const Config&);
class Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Config);
    const char* task() const noexcept override {
        return internal::ISpeechTranscription::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::SpeechTranscriptionRequest&, internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> audio_, text_;
    Config c_;
};
} // namespace trtmc::granite_speech_plus
