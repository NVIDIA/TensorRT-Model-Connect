/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// LancePipeline: vision-language generation (Qwen2.5-VL, Qwen3-VL, InternVL3, Phi4).
// Composes: vision_encoder ITrtModule + text_decoder ITrtModule + LanceKvCache.

#include "families/lance/runtime/image_preprocessor.h"
#include "families/lance/runtime/inference_state.h"
#include "families/lance/runtime/kv_cache.h"
#include "families/lance/runtime/sampler.h"
#include "families/lance/runtime/tokenizer.h"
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

struct LanceConfig {
    std::string primary_task{"vision_language_generation"};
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

class LancePipeline final : public ITextGeneration,
                            public IVisionLanguageGeneration,
                            public internal::IModel,
                            public internal::IImagesTextToText,
                            public internal::ITextContinuation {
  public:
    const char* task() const noexcept override { return config_.primary_task.c_str(); }
    std::int32_t default_max_new_tokens() const override { return config_.prefill_max_length; }

    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;

    LancePipeline(std::unique_ptr<ITrtModule> text_decoder,
                  std::unique_ptr<ITrtModule> vision_encoder,
                  std::unique_ptr<LanceInferenceState> state, LanceConfig config,
                  LancePreprocessConfig vl_preprocess, cudaStream_t stream,
                  std::shared_ptr<ITokenizer> tokenizer = nullptr, std::string model_id_str = "",
                  std::unique_ptr<ITrtModule> prefill = nullptr);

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
    const LancePreprocessConfig& vl_preprocess_config() const { return vl_preprocess_; }
    bool has_vision_encoder() const { return vision_encoder_ != nullptr; }

  private:
    std::mutex generation_mutex_;
    void validate_text_size(std::size_t bytes) const;
    void validate_prefix(const std::vector<int32_t>& ids) const;
    TextResult continue_tokens(const std::vector<int32_t>& ids, const TextGenerationConfig& cfg);
    TextResult generate_image(const std::vector<int32_t>& ids, const LancePreprocessedImage& image,
                              const TextGenerationConfig& cfg);
    std::unique_ptr<ITrtModule> text_decoder_;
    std::unique_ptr<ITrtModule> prefill_;
    std::unique_ptr<ITrtModule> vision_encoder_;
    std::unique_ptr<LanceInferenceState> state_;
    double last_setup_ms_{0.0};
    LanceConfig config_;
    const internal::ConfigField fields_[10] = {
        {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{config_.prefill_max_length},
         "Defaults to the bundle's prefill limit. Explicit nonpositive values select 128."},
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
        {"generation_mode", internal::ConfigKind::String, std::string_view("auto"),
         "Autoregressive decoding (auto, raw, ar, autoregressive)."},
        {"repetition_penalty", internal::ConfigKind::F64, 1.0,
         "Accepted for compatibility. This native sampler does not apply a repetition penalty."},
        {"use_chat_template", internal::ConfigKind::Bool, false,
         "Require false for raw text. The image Task uses the bundle's image prompt."},
    };
    LancePreprocessConfig vl_preprocess_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;

    std::vector<int32_t> generate_from_ids(const std::vector<int32_t>& input_ids,
                                           int32_t max_new_tokens,
                                           const LanceSamplingParams& params);

    // VL generation with vision features injected at image token positions.
    std::vector<int32_t> generate_vl_from_ids(
        const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
        const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
        int32_t feature_dim, int32_t max_new_tokens, const LanceSamplingParams& params);

    std::pair<int32_t, int32_t> resolve_gen_limits(const TextGenerationConfig& cfg) const;

    void reset_generation_context(int32_t prompt_length);

    void run_vl_prefill_token(int32_t token_id, const std::vector<float>& image_features,
                              const std::vector<std::vector<float>>& deepstack_features,
                              int32_t num_features, int32_t feature_dim, int32_t& feature_index,
                              const std::array<int32_t, 3>* mrope_position,
                              std::vector<float>& logits);

    bool run_vl_prefill_batched(const std::vector<int32_t>& input_ids,
                                const std::vector<float>& image_features,
                                const std::vector<std::vector<float>>& deepstack_features,
                                int32_t num_features, int32_t feature_dim,
                                const LanceMropePositions* mrope, std::vector<float>& logits);

    void run_vl_decode_loop(LanceISampler* sampler, const LanceSamplingParams& params,
                            std::vector<int32_t>& output, std::vector<float>& logits,
                            int32_t max_new_tokens, int32_t mrope_position = -1);

    void run_text_step(int32_t token_id, std::vector<float>& logits, int32_t mrope_position = -1);

    // Run a text step with optional vision embedding override.
    void run_text_step_with_embed(int32_t token_id, const float* input_embed, float use_input_embed,
                                  const std::vector<const float*>& deepstack_embeds,
                                  float deepstack_active,
                                  const std::array<int32_t, 3>* mrope_position,
                                  std::vector<float>& logits);

    // Run vision encoder on preprocessed image inputs.
    bool run_vision_encoder(const LancePreprocessedImage& preprocessed,
                            std::vector<float>& image_features,
                            std::vector<std::vector<float>>* deepstack_features = nullptr);
};

} // namespace trtmc
