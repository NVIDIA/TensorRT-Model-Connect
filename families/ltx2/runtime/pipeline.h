/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/ltx2/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>

namespace trtmc::ltx2 {

class Trace;

struct RuntimeConfig {
    std::int32_t width, height, frames, text_length;
    std::int64_t video_tokens, audio_tokens;
    double fps;
    std::int32_t sample_rate;
    float guidance_scale;
    std::vector<float> sigmas, timesteps;
};

RuntimeConfig parse_runtime_config(const std::vector<char>& bytes);

struct Modules {
    std::unique_ptr<ITrtModule> text, connectors, joint, video_decode, audio_decode;
};

class Pipeline final : public internal::IModel, public internal::ITextToAudioVideo {
  public:
    Pipeline(Modules modules, RuntimeConfig config, Tokenizer tokenizer);
    const char* task() const noexcept override { return "text_to_audio_video"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::AudioVideoResult run(const internal::TextToAudioVideoRequest&,
                                   internal::ConfigView) override;

  private:
    struct TextFeatures {
        std::vector<float> embeddings;
        std::vector<std::int32_t> mask;
    };
    struct TextContext {
        std::vector<float> video, audio, mask;
    };
    TextFeatures encode(std::string_view prompt, Trace* trace, const std::string& prefix);
    TextContext connect(TextFeatures negative, TextFeatures positive, Trace* trace);
    std::pair<std::vector<float>, std::vector<float>> velocity(std::vector<float>& video,
                                                               std::vector<float>& audio,
                                                               TextContext& context,
                                                               float timestep);
    Modules modules_;
    RuntimeConfig config_;
    Tokenizer tokenizer_;
    std::vector<internal::ConfigField> fields_;
};

} // namespace trtmc::ltx2
