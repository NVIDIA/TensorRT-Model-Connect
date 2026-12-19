/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// LLaVA 1.5: CLIP image features injected into the Llama decoder prompt.
// Composes: vision_encoder ITrtModule + text_decoder ITrtModule + LlavaKvCache.

#include "families/llava/runtime/image_preprocessor.h"
#include "families/llava/runtime/inference_state.h"
#include "families/llava/runtime/kv_cache.h"
#include "families/llava/runtime/sampler.h"
#include "families/llava/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace trtmc {

struct LlavaConfig {
    int32_t vocab_size{0};
    int32_t id_bos{0};
    int32_t id_eos{0};
    std::vector<int32_t> eos_token_ids;
    int32_t image_token_id{-1};
    int32_t vision_output_dim{0};
    bool has_position_input{true};
    int32_t num_layers{0};
    int32_t prefill_max_length{0};
    // Sequences longer than this use the long LongRoPE factors (0: one regime).
    int32_t rope_long_factor_threshold{0};
    std::string present_k_pattern{"present_k_{i}"};
    std::string present_v_pattern{"present_v_{i}"};
};

class LlavaPipeline final : public internal::IModel,
                            public internal::IImagesTextToText,
                            public internal::ITextContinuation {
  public:
    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest&, internal::ConfigView) override;
    TextResult run(const internal::TextContinuationRequest&, internal::ConfigView) override;

    LlavaPipeline(std::unique_ptr<ITrtModule> text_decoder,
                  std::unique_ptr<ITrtModule> vision_encoder,
                  std::unique_ptr<LlavaInferenceState> state, LlavaConfig config,
                  LlavaPreprocessConfig vl_preprocess, cudaStream_t stream,
                  std::shared_ptr<ITokenizer> tokenizer = nullptr, std::string model_id_str = "",
                  std::unique_ptr<ITrtModule> prefill = nullptr);

    // Token-ID-based generation (for unit tests and internal callers).
    struct GenerationResult {
        std::vector<int32_t> token_ids;
    };
    GenerationResult generate_ids(const std::vector<int32_t>& input_ids,
                                  const TextGenerationConfig& cfg);

    // VL preprocessing config (public for testing).
    const LlavaPreprocessConfig& vl_preprocess_config() const { return vl_preprocess_; }
    bool has_vision_encoder() const { return vision_encoder_ != nullptr; }

  private:
    std::unique_ptr<ITrtModule> text_decoder_;
    std::unique_ptr<ITrtModule> prefill_;
    std::unique_ptr<ITrtModule> vision_encoder_;
    std::unique_ptr<LlavaInferenceState> state_;
    double last_setup_ms_{0.0};
    LlavaConfig config_;
    LlavaPreprocessConfig vl_preprocess_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;
    int32_t rope_long_factor_{0};

    std::vector<int32_t> generate_from_ids(const std::vector<int32_t>& input_ids,
                                           int32_t max_new_tokens,
                                           const LlavaSamplingParams& params);

    // VL generation with vision features injected at image token positions.
    std::vector<int32_t> generate_vl_from_ids(
        const std::vector<int32_t>& input_ids, const std::vector<float>& image_features,
        const std::vector<std::vector<float>>& deepstack_features, int32_t num_features,
        int32_t feature_dim, int32_t max_new_tokens, const LlavaSamplingParams& params);

    std::pair<int32_t, int32_t> resolve_gen_limits(const TextGenerationConfig& cfg) const;

    void reset_generation_context(int32_t prompt_length);
    void reset_sequence_state(int32_t prompt_length);

    void run_vl_prefill_token(int32_t token_id, const std::vector<float>& image_features,
                              const std::vector<std::vector<float>>& deepstack_features,
                              int32_t num_features, int32_t feature_dim, int32_t& feature_index,
                              std::vector<float>& logits);

    bool run_vl_prefill_batched(const std::vector<int32_t>& input_ids,
                                const std::vector<float>& image_features,
                                const std::vector<std::vector<float>>& deepstack_features,
                                int32_t num_features, int32_t feature_dim,
                                std::vector<float>& logits);

    // Recomputes the whole sequence and returns the logits of its last token.
    using SequencePrefill = std::function<void(const std::vector<int32_t>&, std::vector<float>&)>;

    void run_vl_decode_loop(LlavaISampler* sampler, const LlavaSamplingParams& params,
                            std::vector<int32_t>& output, std::vector<float>& logits,
                            int32_t max_new_tokens, const SequencePrefill& prefill_sequence);

    // Select the LongRoPE regime for a new sequence (prompt) of this length.
    void begin_rope_regime(std::size_t sequence_length);

    // Run the next decode step for output.back(); when the sequence first
    // exceeds the LongRoPE threshold, recompute it with the long factors as
    // the reference does.
    void run_decode_step(const std::vector<int32_t>& output, std::vector<float>& logits,
                         const SequencePrefill& prefill_sequence);

    void run_text_step(int32_t token_id, std::vector<float>& logits);

    // Run a text step with optional vision embedding override.
    void run_text_step_with_embed(int32_t token_id, const float* input_embed, float use_input_embed,
                                  const std::vector<const float*>& deepstack_embeds,
                                  float deepstack_active, std::vector<float>& logits);

    // Run vision encoder on preprocessed image inputs.
    bool run_vision_encoder(const LlavaPreprocessedImage& preprocessed,
                            std::vector<float>& image_features,
                            std::vector<std::vector<float>>* deepstack_features = nullptr);
};

} // namespace trtmc
