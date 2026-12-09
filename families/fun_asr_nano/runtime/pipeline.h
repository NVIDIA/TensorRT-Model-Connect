/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/fun_asr_nano/runtime/fbank.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <memory>
#include <unordered_map>
namespace trtmc::fun_asr_nano {
struct Config {
    FbankConfig fbank;
    std::vector<std::vector<std::uint8_t>> tokens;
    std::unordered_map<std::string, std::vector<std::int32_t>> prefixes;
    std::vector<std::int32_t> suffix;
};
std::string decode_tokens(const std::vector<std::int32_t>& ids, const Config& config);
class Pipeline final : public ITranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> audio, std::unique_ptr<ITrtModule> text, Config config);
    TextResult transcribe(const float* samples, std::int32_t count,
                          const TranscriptionConfig& config = {}) override;

  private:
    std::unique_ptr<ITrtModule> audio_, text_;
    Config c_;
};
} // namespace trtmc::fun_asr_nano
