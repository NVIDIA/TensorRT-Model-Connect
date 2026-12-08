/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"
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

class Pipeline final : public IAudioGeneration, public CodeGenerator {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITrtModule> codec);
    AudioResult generate_audio(const std::string&, const AudioGenerationConfig& = {}) override;
    Codes generate_codes(const std::string&, const AudioGenerationConfig& = {}) override;

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_, codec_;
};
} // namespace trtmc::dia
