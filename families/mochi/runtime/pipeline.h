/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/mochi/runtime/t5_tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_backend.h"

#include <functional>
#include <memory>
#include <mutex>

namespace trtmc::mochi {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const std::string& section)>;

struct Profile {
    std::int32_t height;
    std::int32_t width;
    std::int32_t frames;

    void validate() const;
    std::vector<std::int64_t> latent_shape() const;
    std::vector<std::int64_t> frame_shape() const;
};

class Pipeline final : public internal::IModel, public internal::ITextToVideo {
  public:
    Pipeline(ModuleLoader loader, T5Tokenizer tokenizer, Profile profile);

    const char* task() const noexcept override { return internal::ITextToVideo::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest& request,
                              internal::ConfigView config) override;

  private:
    struct Settings {
        std::string negative_prompt;
        int steps;
        float guidance;
        std::uint32_t seed;
        double fps;
    };

    struct Conditioning {
        std::vector<float> embeddings;
        std::vector<float> mask;
    };

    struct TokenizedPrompt {
        std::vector<std::int32_t> ids;
        std::vector<float> mask;
    };

    Settings resolve(internal::ConfigView config) const;
    TokenizedPrompt tokenize(std::string_view prompt) const;
    Conditioning encode(ITrtModule& module, TokenizedPrompt prompt) const;
    std::vector<float> denoise(std::vector<float> sample, const Conditioning& positive,
                               const Conditioning& negative, const Settings& settings) const;
    ImageResult decode(std::vector<float>& sample) const;

    ModuleLoader loader_;
    T5Tokenizer tokenizer_;
    Profile profile_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::mochi
