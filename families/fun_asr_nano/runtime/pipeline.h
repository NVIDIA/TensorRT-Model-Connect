/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/fun_asr_nano/runtime/fbank.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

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
class Pipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    Pipeline(std::unique_ptr<ITrtModule> audio, std::unique_ptr<ITrtModule> text, Config config);
    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView options) override;

  private:
    std::unique_ptr<ITrtModule> audio_, text_;
    Config c_;
};
} // namespace trtmc::fun_asr_nano
