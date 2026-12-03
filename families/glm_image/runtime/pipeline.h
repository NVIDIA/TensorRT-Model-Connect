/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/glm_image/runtime/runtime_config.h"
#include "families/glm_image/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc::glm_image {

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
    double cfg_scale{1.5};
    bool ar_do_sample{true};
    double ar_temperature{0.9};
    double ar_top_p{0.75};
    std::int32_t ar_top_k{16512};
};

// GLM-Image text-to-image pipeline: AR prior token generator -> ByT5 glyph encoder ->
// 30-layer DiT FlowMatch Euler denoiser (with optional CFG) -> FP32 AutoencoderKL VAE decoder.
class Pipeline final : public internal::IModel, public internal::ITextToImage {
  public:
    struct Engines {
        UniqueStream stream;
        std::unique_ptr<ITrtModule> ar_decoder;
        std::unique_ptr<ITrtModule> text_encoder;
        std::unique_ptr<ITrtModule> denoiser;
        std::unique_ptr<ITrtModule> vae_decoder;
    };

    Pipeline(Engines engines, std::unique_ptr<GlmBpeTokenizer> tokenizer,
             std::vector<char> ar_embeddings, RuntimeConfig config);
    ~Pipeline() override;

    const char* task() const noexcept override { return internal::ITextToImage::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest& request,
                    internal::ConfigView config) override;

  private:
    GenerationSettings resolve_settings(internal::ConfigView config) const;
    void gather_ar_embedding(std::int32_t token_id, float* dst) const;
    std::vector<std::int32_t> generate_prior_tokens(std::string_view prompt,
                                                    const GenerationSettings& settings);
    std::vector<float> encode_glyph_embeds(std::string_view prompt, std::int32_t& out_seq_len);
    std::vector<float> predict_velocity(const std::vector<float>& latents,
                                        const std::vector<float>& glyph_embeds,
                                        std::int32_t glyph_seq_len,
                                        const std::vector<std::int32_t>& prior_tokens,
                                        std::int32_t prior_drop, float timestep);
    ImageResult decode_vae(const std::vector<float>& latents);

    Engines engines_;
    std::unique_ptr<GlmBpeTokenizer> tokenizer_;
    std::vector<char> ar_embeddings_;
    RuntimeConfig config_;
    std::vector<internal::ConfigField> fields_;
    std::size_t cache_row_bytes_{0};
    DeviceTensor dummy_kv_;
    std::vector<DeviceTensor> key_cache_;
    std::vector<DeviceTensor> value_cache_;
    std::mutex mutex_;
};

} // namespace trtmc::glm_image
