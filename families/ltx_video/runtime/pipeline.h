/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// LTXVideoPipeline: native C++ runtime for Lightricks LTX-Video.
// All model execution goes through TensorRT component engines.

#include "families/ltx_video/runtime/ltx_video_diffusion_types.h"
#include "families/ltx_video/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc {

struct LTXVideoOptions {
    std::string negative_prompt{"worst quality, inconsistent motion, blurry, jittery, distorted"};
    int32_t frame_rate{25};
    float guidance_rescale{0.0F};
};

LTXVideoOptions parse_ltx_video_options(const std::string& config_json);

void validate_ltx_profile(const LTXVideoDiffusionConfig&, const LTXVideoOptions&);

class LTXVideoPipeline final : public IImageGeneration,
                               public internal::IModel,
                               public internal::ITextToVideo,
                               public internal::ITextToImage {
  public:
    LTXVideoPipeline(std::unique_ptr<ITrtModule> text_encoder, std::unique_ptr<ITrtModule> denoiser,
                     std::unique_ptr<ITrtModule> vae, LTXVideoDiffusionConfig config,
                     LTXVideoOptions options, std::shared_ptr<ITokenizer> tokenizer,
                     std::string model_id_str, std::string primary_task = "image_generation");
    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::VideoResult run(const internal::TextToVideoRequest&, internal::ConfigView) override;
    ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;

    ~LTXVideoPipeline() override;

    ImageResult generate_image(const std::string& prompt,
                               const ImageGenerationConfig& cfg = {}) override;

  private:
    bool run_t5_encoder(const std::vector<int32_t>& input_ids, std::vector<float>& text_embeddings,
                        int32_t& real_tokens);
    bool encode_prompt(const std::string& prompt, const std::string& negative_prompt,
                       std::vector<float>& prompt_embeddings, int32_t& prompt_tokens,
                       std::vector<float>& negative_embeddings, int32_t& negative_tokens);
    bool run_denoiser(const std::vector<float>& packed_latents,
                      const std::vector<float>& text_embeddings, int32_t real_tokens,
                      float timestep, std::vector<float>& output);
    bool decode_vae(const std::vector<float>& packed_latents, LTXVideoResult& result);

    bool denoise_loop(std::vector<float>& latents, const std::vector<float>& prompt_embeddings,
                      int32_t prompt_tokens, const std::vector<float>& negative_embeddings,
                      int32_t negative_tokens, int32_t num_steps, float guidance_scale);
    bool compute_velocity_for_step(const std::vector<float>& latents,
                                   const std::vector<float>& prompt_embeddings,
                                   int32_t prompt_tokens,
                                   const std::vector<float>& negative_embeddings,
                                   int32_t negative_tokens, float timestep, float guidance_scale,
                                   std::vector<float>& cond, std::vector<float>& uncond,
                                   std::vector<float>& velocity);

    std::unique_ptr<ITrtModule> text_encoder_;
    std::unique_ptr<ITrtModule> denoiser_;
    std::unique_ptr<ITrtModule> vae_;
    LTXVideoDiffusionConfig config_;
    LTXVideoOptions options_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;
    std::string primary_task_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
    ImageResult generate_clip(const std::string&, const ImageGenerationConfig&,
                              Span<const float> initial, const std::string& negative_prompt);
    ImageResult run_clip(std::string_view, Span<const float>, internal::ConfigView);
};

} // namespace trtmc
