/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cogview4/runtime/runtime_config.h"
#include "families/cogview4/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::cogview4 {

struct StreamDeleter {
    void operator()(cudaStream_t stream) const noexcept {
        if (stream != nullptr)
            cudaStreamDestroy(stream);
    }
};
using UniqueStream = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDeleter>;

struct GenerationSettings {
    std::uint64_t seed{0};
    std::int32_t num_steps{50};
    double cfg_scale{5.0};
    std::string negative_prompt;
    float original_height{1024.0F};
    float original_width{1024.0F};
    float crop_top{0.0F};
    float crop_left{0.0F};
};

// CogView4 text-to-image pipeline: GlmModel hidden_states[-2] encoder ->
// 28-layer CogView4Transformer2DModel FlowMatch Euler denoiser -> FP32 AutoencoderKL VAE decoder.
class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    struct Engines {
        UniqueStream stream;
        std::unique_ptr<ITrtModule> text_encoder;
        std::unique_ptr<ITrtModule> denoiser;
        std::unique_ptr<ITrtModule> vae_decoder;
    };

    Pipeline(Engines engines, std::unique_ptr<GlmBpeTokenizer> tokenizer,
             std::vector<char> text_embeddings, RuntimeConfig config);
    ~Pipeline() override;

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest& request,
                    internal::ConfigView config) override;

  private:
    GenerationSettings resolve_settings(internal::ConfigView config) const;
    void gather_text_embedding(std::int32_t token_id, float* dst) const;
    std::vector<float> encode_prompt_embeds(std::string_view prompt, std::int32_t& out_seq_len);
    std::vector<float> predict_velocity(const std::vector<float>& latents,
                                        const std::vector<float>& prompt_embeds,
                                        std::int32_t seq_len, float timestep,
                                        const GenerationSettings& settings);
    ImageResult decode_vae(const std::vector<float>& latents);
    void drain_stream() noexcept;

    Engines engines_;
    std::unique_ptr<GlmBpeTokenizer> tokenizer_;
    std::vector<char> text_embeddings_;
    RuntimeConfig config_;
    std::vector<internal::ConfigField> fields_;
    std::mutex mutex_;
};

} // namespace trtmc::cogview4
