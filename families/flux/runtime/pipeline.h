/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// FluxPipeline: FLUX diffusion pipeline with T5 + CLIP text encoders,
// denoiser, and VAE. Uses ITrtModule::forward() for all GPU work.

#include "families/flux/runtime/flux_diffusion_types.h"
#include "families/flux/runtime/flux_generation_plan.h"
#include "families/flux/runtime/gpu_matmul.h"
#include "families/flux/runtime/tokenizer.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc {

class FluxPipeline final : public IImageGeneration,
                           public IImageBatchGeneration,
                           public internal::IModel,
                           public internal::ITextToImage,
                           public internal::IBatchTextToImage {
  public:
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    ImageResult run(const internal::TextToImageRequest&, internal::ConfigView) override;
    std::vector<ImageResult> run_batch(const internal::BatchTextToImageRequest&) override;

    FluxPipeline(std::vector<std::unique_ptr<ITrtModule>> text_encoders,
                 std::unique_ptr<ITrtModule> denoiser, std::unique_ptr<ITrtModule> vae,
                 FluxDiffusionConfig config, FluxPreprocessorWeights weights,
                 std::shared_ptr<ITokenizer> tokenizer, std::unique_ptr<ITokenizer> clip_tokenizer,
                 std::string model_id_str, std::shared_ptr<void> distributed_owner = nullptr,
                 int32_t parallel_rank = 0, int32_t parallel_size = 1, std::string primary = {});

    ~FluxPipeline() override;

    ImageResult generate_image(const std::string& prompt,
                               const ImageGenerationConfig& cfg = {}) override;

    // Batched generation override: per-sample seeds, internal chunking against
    // ``config_.max_batch_size.dit``. The single-prompt ``generate_image`` is a
    // thin wrapper around this — see pipeline.cpp.
    std::vector<ImageResult>
    generate_image_batch(const std::vector<std::string>& prompts,
                         const std::vector<std::uint32_t>& per_sample_seeds,
                         const ImageGenerationConfig& cfg = {}) override;

  private:
    mutable FluxGpuMatmul matmul_;
    std::int32_t packed_channels_{};
    std::int32_t native_batch_size_{1};
    std::string primary_;
    std::vector<internal::ConfigField> fields_;
    std::mutex execution_;
    bool legacy_diagnostics_{false};
    std::vector<ImageResult> generate_batch(const std::vector<std::string_view>&,
                                            const std::vector<std::uint32_t>&,
                                            const ImageGenerationConfig&, bool legacy_diagnostics);
    struct Settings {
        ImageGenerationConfig config;
        std::uint32_t seed;
    };
    Settings settings(internal::ConfigView, bool batch) const;
    void validate_input(const internal::TextToImageRequest&) const;
    bool run_clip_encoder(const std::vector<int32_t>& input_ids, std::vector<float>& pooled_output);
    bool run_t5_encoder(int32_t encoder_idx, const std::vector<int32_t>& input_ids,
                        std::vector<float>& text_embeddings);
    // Batched T5: returns ``[B, seq_len, te_dim]`` packed contiguous (row-major).
    bool run_t5_encoder_batch(int32_t encoder_idx,
                              const std::vector<std::vector<int32_t>>& batch_input_ids,
                              std::vector<float>& text_embeddings_batch);
    bool run_flux_denoiser(const std::vector<float>& hidden,
                           const std::vector<float>& encoder_hidden, const std::vector<float>& temb,
                           const std::vector<float>& cos_vals, const std::vector<float>& sin_vals,
                           std::vector<float>& output);
    // Batched FLUX.1 denoiser: leading dim ``B`` threaded through all five
    // inputs (hidden, encoder_hidden, temb, rotary_cos, rotary_sin). RoPE
    // tables are position-shared across the batch but still bound as
    // ``[B, total_seq, head_dim]`` because the dynamic engine input declares
    // a leading batch dim — see flux_dit_builder._build_flux_dit_dynamic.
    bool run_flux_denoiser_batch(int32_t batch, const std::vector<float>& hidden,
                                 const std::vector<float>& encoder_hidden,
                                 const std::vector<float>& temb, const std::vector<float>& cos_vals,
                                 const std::vector<float>& sin_vals, std::vector<float>& output);
    // FLUX.2: denoiser with baked temb MLP + context embedder
    bool run_flux2_denoiser(const std::vector<float>& hidden,
                            const std::vector<float>& encoder_hidden, float timestep,
                            float guidance, const std::vector<float>& cos_vals,
                            const std::vector<float>& sin_vals, std::vector<float>& output);
    bool run_flux2_denoiser_batch(int32_t batch, const std::vector<float>& hidden,
                                  const std::vector<float>& encoder_hidden, float timestep,
                                  float guidance, const std::vector<float>& cos_vals,
                                  const std::vector<float>& sin_vals, std::vector<float>& output);

    void compute_flux_timestep_embedding(float timestep, float guidance,
                                         const std::vector<float>& pooled_text,
                                         std::vector<float>& temb) const;
    void compute_flux_rope(int32_t h_patches, int32_t w_patches, int32_t text_seq_len,
                           std::vector<float>& cos_out, std::vector<float>& sin_out) const;

    bool prepare_conditioning(const std::string& prompt, const ImageGenerationConfig& cfg,
                              diffusion::FluxGenerationPlan& plan,
                              std::vector<float>& pooled_output,
                              std::vector<float>& text_embeddings);
    void prepare_denoising_state(const diffusion::FluxGenerationPlan& plan,
                                 const std::vector<float>& text_embeddings,
                                 std::vector<float>& encoder_hidden, std::vector<float>& cos_vals,
                                 std::vector<float>& sin_vals, std::vector<float>& latents);
    bool run_denoising(const diffusion::FluxGenerationPlan& plan,
                       const std::vector<float>& pooled_output, std::vector<float>& encoder_hidden,
                       std::vector<float>& cos_vals, std::vector<float>& sin_vals,
                       std::vector<float>& latents, const std::vector<float>& negative_hidden);
    // FLUX.2-klein true CFG: encodes the unconditional prompt. The FLUX.2
    // encoder output feeds the denoiser directly, so no projection is needed.
    bool encode_flux2_negative(const std::string& negative_prompt,
                               std::vector<float>& negative_hidden);
    bool decode_and_convert(const diffusion::FluxGenerationPlan& plan, std::vector<float>& latents,
                            ImageResult& result);

    // Current single-sample path. Uses the same generate_image() steps but
    // accepts an explicit per-sample seed so the batched path can drive RNG.
    // Used both by the public generate_image() wrapper and the chunk-size-1
    // branch inside generate_image_batch().
    ImageResult generate_one_for_batch(const std::string& prompt, std::uint32_t per_sample_seed,
                                       const ImageGenerationConfig& cfg);

    // --- Batched chunk helpers (CCN gate decomposition of generate_image_batch).
    //
    // These are private helpers split out purely to keep ``generate_image_batch``
    // under the cyclomatic-complexity budget enforced by
    // ``tools/check_cyclomatic_complexity.py``. They are not part of the
    // public task contract and must only be called from inside the batched
    // path.

    // Drive one chunk (``chunk_size > 1``) of the batched pipeline end-to-end:
    // T5 + CLIP, context-embed, RoPE replication, per-sample latents init,
    // batched denoiser loop, then B sequential VAE decodes. Returns the
    // produced ``ImageResult`` objects for this chunk (size == ``B``). Sub-stage
    // failures raise an exception.
    std::vector<ImageResult>
    generate_image_batch_chunk(const std::vector<std::string_view>& prompts,
                               const std::vector<std::uint32_t>& per_sample_seeds,
                               std::size_t chunk_begin, int32_t B,
                               const ImageGenerationConfig& cfg);

    // Steps 1-8 for a single chunk: prepares the batched conditioning tensors
    // (pooled CLIP, T5 + context-embed, RoPE replicated, initial latents) used
    // by the batched denoiser loop. Returns ``false`` if T5/CLIP failed.
    bool prepare_flux_batch_conditioning(
        const std::vector<std::string_view>& prompts,
        const std::vector<std::uint32_t>& per_sample_seeds, std::size_t chunk_begin, int32_t B,
        const ImageGenerationConfig& cfg, diffusion::FluxGenerationPlan& plan,
        std::vector<float>& pooled_batch, std::vector<float>& encoder_hidden_batch,
        std::vector<float>& cos_batch, std::vector<float>& sin_batch,
        std::vector<float>& latents_batch);

    // Step 10 batched: drives the denoising loop with leading-dim ``B`` and
    // mutates ``latents_batch`` in place. Returns ``false`` if any denoiser
    // forward fails.
    bool run_flux_denoising_loop_batch(int32_t B, const diffusion::FluxGenerationPlan& plan,
                                       const std::vector<float>& pooled_batch,
                                       const std::vector<float>& encoder_hidden_batch,
                                       const std::vector<float>& cos_batch,
                                       const std::vector<float>& sin_batch,
                                       std::vector<float>& latents_batch);

    // Steps 11-13 batched: ``B`` sequential VAE decodes (VAE is always sliced
    // at ``B=1`` — Decision E). Appends results to ``out``.
    void decode_flux_vae_per_sample(int32_t B, const diffusion::FluxGenerationPlan& plan,
                                    const std::vector<float>& latents_batch,
                                    std::vector<ImageResult>& out);

    // Step 4 batched: per-sample CLIP encode for one chunk.
    void run_flux_clip_batch_for_chunk(const std::vector<std::string>& prepared_prompts, int32_t B,
                                       std::vector<float>& pooled_batch);

    // Step 6 batched: FLUX.1 context-embedder projection (no-op for FLUX.2,
    // which embeds inside the engine). Writes ``[B, text_seq, dit_dim]``.
    void project_flux_context_embed_batch(const std::vector<float>& text_embeddings_batch,
                                          int32_t B, int32_t text_seq, int32_t t5_dim,
                                          int32_t dit_dim, bool is_flux2,
                                          std::vector<float>& encoder_hidden_batch);

    // Pre-loop setup for ``run_flux_denoising_loop_batch``: chooses the
    // ``embed_hidden`` closure based on FLUX.1 vs FLUX.2 weights.
    std::function<void(const std::vector<float>&, std::vector<float>&)>
    make_flux_embed_hidden_for_batch(bool is_flux2, const diffusion::FluxPackLayout& layout,
                                     int32_t dit_dim);

    // Keep the distributed communicator alive until after TRT modules are destroyed.
    std::shared_ptr<void> distributed_owner_;
    int32_t parallel_rank_{0};
    int32_t parallel_size_{1};
    std::vector<std::unique_ptr<ITrtModule>> text_encoders_;
    std::unique_ptr<ITrtModule> denoiser_;
    std::unique_ptr<ITrtModule> vae_;
    FluxDiffusionConfig config_;
    FluxPreprocessorWeights weights_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::unique_ptr<ITokenizer> clip_tokenizer_;
    std::string model_id_;

    int32_t h_latent_{0};
    int32_t w_latent_{0};
    int32_t num_img_tokens_{0};
};

} // namespace trtmc
