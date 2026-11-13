/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
#include "families/higgs_audio_v2/runtime/tokenizer.h"
namespace trtmc::higgs_audio_v2 {
struct Codes {
    std::vector<std::int32_t> values;
    std::int32_t frames{0};
};
class Pipeline final : public IAudioGeneration {
  public:
    Pipeline(std::unique_ptr<ITrtModule> decoder, std::unique_ptr<ITrtModule> codec, Tokenizer);
    AudioResult generate_audio(const std::string&, const AudioGenerationConfig& = {}) override;
    Codes generate_codes(const std::string&, const AudioGenerationConfig& = {});

  private:
    std::unique_ptr<ITrtModule> decoder_, codec_;
    Tokenizer tokenizer_;
};
} // namespace trtmc::higgs_audio_v2
