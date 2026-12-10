/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/kandinsky/runtime/scheduler.h"
#include "families/kandinsky/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <functional>
#include <mutex>

namespace trtmc::kandinsky {

using ModuleLoader = std::function<std::unique_ptr<ITrtModule>(const char*)>;

struct RuntimeConfig {
    int height;
    int width;
    int decoder_length;
    int decoder_text_width;
    int prior_length;
    int prior_text_width;
    int embedding_dim;
    int vision_size;
    std::vector<double> prior_alphas;
    std::vector<double> decoder_alphas;
    std::vector<float> embedding_mean;
    std::vector<float> embedding_std;
};

RuntimeConfig parse_config(std::string_view json);

class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    Pipeline(const ModuleLoader& load, std::string_view prior_json, std::string_view decoder_json,
             RuntimeConfig config);
    const char* task() const noexcept override { return ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

  private:
    struct Text {
        std::vector<float> hidden;
        std::vector<float> pooled;
        std::vector<float> mask;
    };
    struct Settings {
        std::string_view negative;
        bool have_negative;
        int steps;
        int prior_steps;
        float guidance;
        float prior_guidance;
        std::uint64_t seed;
    };

    Settings resolve(internal::ConfigView config) const;
    Text encode_prior(std::string_view prompt);
    Text encode_decoder(std::string_view prompt);
    std::vector<float> predict_prior(std::vector<float>& latent, Text& text, float time);
    std::vector<float> predict_noise(std::vector<float>& latent, Text& text,
                                     std::vector<float>& image, float time);
    std::vector<float> zero_image_embedding();
    void run_prior(std::vector<float>& latent, Text& positive, Text& negative, int time,
                   double previous, float guidance, Noise& noise);

    RuntimeConfig cfg_;
    ClipTokenizer prior_tokenizer_;
    std::unique_ptr<ITokenizer> decoder_tokenizer_;
    std::unique_ptr<ITrtModule> prior_text_;
    std::unique_ptr<ITrtModule> prior_vision_;
    std::unique_ptr<ITrtModule> prior_;
    std::unique_ptr<ITrtModule> decoder_text_;
    std::unique_ptr<ITrtModule> unet_;
    std::unique_ptr<ITrtModule> movq_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::kandinsky
