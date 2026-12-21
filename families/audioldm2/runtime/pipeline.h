/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/audioldm2/runtime/bpe.h"
#include "families/audioldm2/runtime/t5.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
namespace trtmc::audioldm2 {
using Modules = std::array<std::unique_ptr<ITrtModule>, 8>;
using Schedules = std::map<int, std::vector<std::array<float, 3>>>;
class Pipeline final : public IAudioDiffusionGeneration {
  public:
    Pipeline(Modules, BpeTokenizer, T5Tokenizer, Schedules, std::vector<float>);
    AudioResult generate_audio(const std::string&, const AudioDiffusionConfig& = {}) override;

  private:
    struct Tokens {
        std::vector<std::int32_t> clap, t5;
    };
    Tokens tokenize(const std::string&) const;
    struct Conditioning {
        std::vector<float> text, mask, language;
    };
    Conditioning condition(const Tokens&, const Tokens&);
    Modules modules_;
    BpeTokenizer clap_;
    T5Tokenizer t5_;
    Schedules schedules_;
    std::vector<float> time_exponents_;
};
} // namespace trtmc::audioldm2
