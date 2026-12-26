/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// CanaryPipeline: encoder-decoder speech-to-text pipeline.
// Uses ITrtModule(encoder) + ITrtModule(decoder) + CanaryInferenceState.

#include "families/canary/runtime/canary_config.h"
#include "families/canary/runtime/inference_state.h"
#include "families/canary/runtime/kv_cache.h"
#include "families/canary/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

namespace trtmc {

struct MelFilterbank;
struct CanaryBatchSegment;
struct CanaryBatchWorkGroup;

class CanaryPipeline final : public internal::IModel,
                             public internal::ISpeechTranscription,
                             public internal::ISpeechTranslation,
                             public internal::IBatchSpeechTranscription,
                             public internal::IBatchSpeechTranslation,
                             public internal::IMixedBatchSpeechToText,
                             public ITranscription,
                             public IBatchTranscription {
  public:
    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override;

    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView config) override;
    TextResult run(const internal::SpeechTranslationRequest& request,
                   internal::ConfigView config) override;

    internal::BatchTextResult
    run_batch(const internal::BatchSpeechTranscriptionRequest& request) override;
    internal::BatchTextResult
    run_batch(const internal::BatchSpeechTranslationRequest& request) override;
    internal::BatchTextResult
    run_batch(const internal::MixedBatchSpeechToTextRequest& request) override;

    CanaryPipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<CanaryInferenceState> state, CanaryConfig canary_config,
                   int32_t hidden_size, int32_t num_decoder_layers, MelFilterbank mel_fb,
                   int32_t mel_n_fft, int32_t mel_win_length, int32_t mel_hop_length,
                   int32_t mel_chunk_length, int32_t mel_sampling_rate, float mel_preemph,
                   bool mel_normalize_per_feature, cudaStream_t stream,
                   std::shared_ptr<ITokenizer> tokenizer = nullptr,
                   std::string task = std::string(internal::ISpeechTranscription::kTask),
                   std::string model_id_str = "");

    ~CanaryPipeline() override;

    TextResult transcribe(const float* audio_data, int32_t num_samples,
                          const TranscriptionConfig& cfg) override;
    std::vector<TextResult>
    transcribe_batch(const std::vector<TranscriptionRequest>& requests) override;

  private:
    TextResult transcribe_segment(const float* audio_data, int32_t num_samples,
                                  int32_t input_sample_rate,
                                  const std::vector<int32_t>& initial_tokens,
                                  int32_t max_output_tokens, int32_t beam_size,
                                  float length_penalty);
    void transcribe_batch_group(const CanaryBatchWorkGroup& group,
                                const std::vector<CanaryBatchSegment>& work,
                                const std::vector<TranscriptionRequest>& requests,
                                std::vector<TextResult>& segment_results);
    void run_encoder(const float* mel_data, int32_t mel_bins, int32_t mel_length,
                     int32_t valid_mel_frames);
    void run_encoder_batch(const std::vector<std::vector<float>>& mel_data, int32_t mel_bins,
                           int32_t mel_length, const std::vector<int32_t>& valid_mel_frames);
    void validate_projected_cross_kv();
    void bind_projected_cross_kv(const std::vector<int32_t>& lane_to_sample,
                                 std::size_t sample_count);
    void setup_cross_attention(int32_t actual_enc_seq_len);
    void setup_cross_attention(const std::vector<int32_t>& actual_enc_seq_lens,
                               const std::vector<int32_t>& lane_to_sample);
    std::vector<int32_t> run_decoder(const std::vector<int32_t>& initial_tokens,
                                     int32_t max_new_tokens, int32_t beam_size,
                                     float length_penalty);
    std::vector<std::vector<int32_t>>
    run_decoder_batch(const std::vector<std::vector<int32_t>>& initial_tokens,
                      const std::vector<int32_t>& max_new_tokens, int32_t beam_size,
                      float length_penalty, const std::vector<int32_t>& actual_enc_seq_lens);
    std::vector<std::vector<int32_t>>
    run_greedy_decoder_batch(const std::vector<std::vector<int32_t>>& initial_tokens,
                             const std::vector<int32_t>& max_new_tokens);
    std::vector<std::vector<int32_t>>
    run_beam_decoder_batch(const std::vector<std::vector<int32_t>>& initial_tokens,
                           const std::vector<int32_t>& max_new_tokens, int32_t beam_size,
                           float length_penalty, const std::vector<int32_t>& actual_enc_seq_lens);
    std::vector<int32_t> run_beam_decoder(const std::vector<int32_t>& initial_tokens,
                                          int32_t max_new_tokens, int32_t beam_size,
                                          float length_penalty);
    void run_decoder_step(int32_t token_id, std::vector<float>& logits);
    void run_decoder_step_batch(const std::vector<int32_t>& token_ids, std::vector<float>& logits);
    void ensure_beam_state_capacity(int32_t beam_size);
    CanaryKvCache& batch_cache();
    const CanaryKvCache& batch_cache() const;
    void ensure_batch_beam_state();

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<CanaryInferenceState> state_;
    std::vector<std::unique_ptr<CanaryInferenceState>> beam_states_a_;
    std::vector<std::unique_ptr<CanaryInferenceState>> beam_states_b_;
    std::unique_ptr<CanaryInferenceState> batch_beam_state_;
    CanaryConfig canary_config_;
    int32_t hidden_size_;
    int32_t num_decoder_layers_;
    std::unique_ptr<MelFilterbank> mel_fb_;
    int32_t mel_n_fft_;
    int32_t mel_win_length_;
    int32_t mel_hop_length_;
    int32_t mel_chunk_length_;
    int32_t mel_sampling_rate_;
    float mel_preemph_;
    bool mel_normalize_per_feature_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string task_;
    std::string model_id_;

    void* cross_kv_ptr_{nullptr};
    std::size_t cross_kv_sample_bytes_{0};
    // Single-GPU bundles: the encoder outputs each decoder layer's projected
    // cross-attention K/V (cross_k_<i>, cross_v_<i>, in that order here).
    bool projected_cross_kv_{false};
    std::vector<std::vector<int64_t>> cross_head_shapes_;
    std::vector<std::size_t> cross_head_sample_bytes_;
    std::vector<void*> cross_head_lanes_;
    int32_t encoder_batch_capacity_{1};
    int32_t decoder_lane_capacity_{1};
    std::vector<float> cross_attention_mask_;
};

} // namespace trtmc
