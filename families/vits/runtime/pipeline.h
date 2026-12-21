/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/vits/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

namespace trtmc::vits {
struct Config {
    std::int32_t token_capacity{128}, flow_size{192}, max_frames{1024};
    std::int32_t upsample_factor{256}, sample_rate{16000};
};

class Pipeline final : public internal::IModel, public internal::ITextToSpeech {
  public:
    Pipeline(std::unique_ptr<ITrtModule> conditioning, std::unique_ptr<ITrtModule> synthesis,
             Tokenizer tokenizer, Config config);
    const char* task() const noexcept override { return internal::ITextToSpeech::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioResult run(const internal::TextToSpeechRequest&, internal::ConfigView) override;

  private:
    using InputBuffers = std::unordered_map<std::string, DeviceTensor>;
    TensorMap forward(ITrtModule& module, InputBuffers& buffers, const TensorMap& inputs);

    // The modules bind these device buffers and are destroyed before the buffers.
    InputBuffers conditioning_inputs_, synthesis_inputs_;

    std::unique_ptr<ITrtModule> conditioning_, synthesis_;
    Tokenizer tokenizer_;
    Config config_;
    bool stream_failed_{};
};
} // namespace trtmc::vits
