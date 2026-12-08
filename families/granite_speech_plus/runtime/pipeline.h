/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/granite_speech_plus/runtime/mel.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::granite_speech_plus {
struct Config {
    MelConfig mel;
    std::vector<std::vector<std::uint8_t>> tokens;
    std::vector<std::int32_t> prompt_ids;
    int hidden_size{2048}, vocab_size{100353}, audio_token_id{100352}, eos_token_id{100257};
};
std::string decode_tokens(const std::vector<std::int32_t>&, const Config&);
class Pipeline final : public ITranscription, public ITranscriptionDefaults {
  public:
    Pipeline(std::unique_ptr<ITrtModule>, std::unique_ptr<ITrtModule>, Config);
    using ITranscription::transcribe;
    TextResult transcribe(const float*, std::int32_t, const TranscriptionConfig&) override;
    std::int32_t default_max_output_tokens() const noexcept override { return 128; }

  private:
    std::unique_ptr<ITrtModule> audio_, text_;
    Config c_;
};
} // namespace trtmc::granite_speech_plus
