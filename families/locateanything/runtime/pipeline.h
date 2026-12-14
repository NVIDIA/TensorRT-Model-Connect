/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// LocateAnything groundings and raw text continuations share the text decoder.
// Composes: vision_encoder ITrtModule + text_decoder ITrtModule + LocateanythingKvCache.

#include "families/locateanything/runtime/image_preprocessor.h"
#include "families/locateanything/runtime/inference_state.h"
#include "families/locateanything/runtime/kv_cache.h"
#include "families/locateanything/runtime/sampler.h"
#include "families/locateanything/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace trtmc {

// Decode generated LocateAnything tokens while preserving the model's semantic
// localization tokens. The generic BPE decoder intentionally removes tokens
// marked as special, but LocateAnything uses <ref>, <box>, and <0>..<1000> as
// part of its user-visible answer.
std::string locateanything_decode_generated_text(const ITokenizer& tokenizer,
                                                 const std::vector<int32_t>& token_ids);

// LocateAnything currently implements only slow/autoregressive decoding. The
// model's fast and hybrid modes require the Parallel Box Decoding runtime and
// must be rejected rather than silently treated as AR.
std::string locateanything_resolve_generation_mode(std::string mode);

struct LocateAnythingConfig {
    int32_t vocab_size{0};
    int32_t id_bos{0};
    int32_t id_eos{0};
    int32_t image_token_id{-1};
    int32_t vision_output_dim{0};
    bool has_position_input{true};
    int32_t num_layers{0};
    int32_t prefill_max_length{0};
    std::string present_k_pattern{"present_k_{i}"};
    std::string present_v_pattern{"present_v_{i}"};
};

class LocateAnythingPipeline final : public ITextGeneration,
                                     public IVisionLanguageGeneration,
                                     public internal::IModel,
                                     public internal::IImagesTextToText,
                                     public internal::ITextContinuation {
  public:
    const char* task() const noexcept override { return primary_task_.c_str(); }
    std::int32_t default_max_new_tokens() const override { return config_.prefill_max_length; }

    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;

    LocateAnythingPipeline(
        std::unique_ptr<ITrtModule> text_decoder, std::unique_ptr<ITrtModule> vision_encoder,
        std::unique_ptr<LocateanythingInferenceState> state, LocateAnythingConfig config,
        LocateAnythingPreprocessConfig vl_preprocess, cudaStream_t stream,
        std::shared_ptr<ITokenizer> tokenizer = nullptr, std::string model_id_str = "",
        std::unique_ptr<ITrtModule> prefill = nullptr,
        std::string primary_task = std::string(internal::IImagesTextToText::kTask));

    TextResult generate(const std::string& prompt, const TextGenerationConfig& cfg = {}) override;

    TextResult generate(const std::string& prompt, const float* image_pixels, int32_t image_height,
                        int32_t image_width, const TextGenerationConfig& cfg = {}) override;

    // Token-ID-based generation (for unit tests and internal callers).
    struct GenerationResult {
        std::vector<int32_t> token_ids;
    };
    GenerationResult generate_ids(const std::vector<int32_t>& input_ids,
                                  const TextGenerationConfig& cfg);

    // VL preprocessing config (public for testing).
    const LocateAnythingPreprocessConfig& vl_preprocess_config() const { return vl_preprocess_; }
    bool has_vision_encoder() const { return vision_encoder_ != nullptr; }

  private:
    std::mutex generation_mutex_;
    std::string primary_task_;
    void validate_text_size(std::size_t bytes) const;
    void validate_prefix(const std::vector<int32_t>& ids) const;
    TextResult continue_tokens(const std::vector<int32_t>& ids, const TextGenerationConfig& cfg);
    TextResult ground(const std::vector<int32_t>& ids, const LocateAnythingPreprocessedImage& image,
                      const TextGenerationConfig& cfg);
    std::unique_ptr<ITrtModule> text_decoder_;
    std::unique_ptr<ITrtModule> prefill_;
    std::unique_ptr<ITrtModule> vision_encoder_;
    std::unique_ptr<LocateanythingInferenceState> state_;
    double last_setup_ms_{0.0};
    LocateAnythingConfig config_;
    const internal::ConfigField fields_[10] = {
        {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{config_.prefill_max_length},
         "Defaults to the bundle's prefill length. Nonpositive values select 128."},
        {"temperature", internal::ConfigKind::F64, 1.0, "Nonnegative native sampling temperature."},
        {"top_k", internal::ConfigKind::I64, std::int64_t{1},
         "Top-k sampling cutoff. Nonpositive values leave the vocabulary unrestricted when "
         "sampling."},
        {"top_p", internal::ConfigKind::F64, 1.0, "Nucleus sampling cutoff."},
        {"min_p", internal::ConfigKind::F64, 0.0, "Minimum relative token probability."},
        {"seed", internal::ConfigKind::I64, std::int64_t{-1},
         "Native sampler seed. Negative selects the default."},
        {"eos_token_id", internal::ConfigKind::I64, std::int64_t{-1},
         "Override the checkpoint end token. Negative selects the checkpoint default."},
        {"use_chat_template", internal::ConfigKind::Bool, false,
         "Only the fixed grounding prompt or raw continuation is supported."},
        {"generation_mode", internal::ConfigKind::String, std::string_view("auto"),
         "Autoregressive decoding (auto, ar, slow, autoregressive)."},
        {"repetition_penalty", internal::ConfigKind::F64, 1.0,
         "Accepted for compatibility. This native sampler does not apply a repetition penalty."},
    };

    LocateAnythingPreprocessConfig vl_preprocess_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;

    std::vector<int32_t> generate_from_ids(const std::vector<int32_t>& input_ids,
                                           int32_t max_new_tokens,
                                           const LocateAnythingSamplingParams& params);

    // VL generation with vision features injected at image token positions.
    std::vector<int32_t> generate_vl_from_ids(
        const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
        const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
        int32_t feature_dim, int32_t max_new_tokens, const LocateAnythingSamplingParams& params);

    std::pair<int32_t, int32_t> resolve_gen_limits(const TextGenerationConfig& cfg) const;

    void reset_generation_context(int32_t prompt_length);

    void run_vl_prefill_token(int32_t token_id, const std::vector<float>& image_features,
                              const std::vector<std::vector<float>>& deepstack_features,
                              int32_t num_features, int32_t feature_dim, int32_t& feature_index,
                              std::vector<float>& logits);

    bool run_vl_prefill_batched(const std::vector<int32_t>& input_ids,
                                const std::vector<float>& image_features,
                                const std::vector<std::vector<float>>& deepstack_features,
                                int32_t num_features, int32_t feature_dim,
                                std::vector<float>& logits);

    void run_vl_decode_loop(LocateAnythingISampler* sampler,
                            const LocateAnythingSamplingParams& params,
                            std::vector<int32_t>& output, std::vector<float>& logits,
                            int32_t max_new_tokens);

    void run_text_step(int32_t token_id, std::vector<float>& logits);

    // Run a text step with optional vision embedding override.
    void run_text_step_with_embed(int32_t token_id, const float* input_embed, float use_input_embed,
                                  const std::vector<const float*>& deepstack_embeds,
                                  float deepstack_active, std::vector<float>& logits);

    // Run vision encoder on preprocessed image inputs.
    bool run_vision_encoder(const LocateAnythingPreprocessedImage& preprocessed,
                            std::vector<float>& image_features,
                            std::vector<std::vector<float>>* deepstack_features = nullptr);
};

} // namespace trtmc
