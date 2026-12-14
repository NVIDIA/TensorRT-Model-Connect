/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>
namespace trtmc::dia {
struct Codes {
    std::vector<std::int32_t> values;
    std::int32_t frames{0};
};
// Family-owned diagnostics use virtual dispatch against the loaded runtime.
class CodeGenerator {
  public:
    virtual ~CodeGenerator() = default;
    virtual Codes generate_codes(const std::string&, const AudioGenerationConfig&) = 0;
};

class Pipeline final : public IAudioGeneration,
                       public CodeGenerator,
                       public internal::IModel,
                       public internal::ITextToSpeech {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITrtModule> codec, std::string primary_task = "text_to_speech");
    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;
    AudioResult generate_audio(const std::string&, const AudioGenerationConfig& = {}) override;
    Codes generate_codes(const std::string&, const AudioGenerationConfig& = {}) override;

  private:
    Codes generate_codes_locked(const std::string&, const AudioGenerationConfig&);
    std::unique_ptr<ITrtModule> encoder_, decoder_, codec_;
    const std::string primary_task_;
    std::mutex engine_mutex_;
};
} // namespace trtmc::dia
