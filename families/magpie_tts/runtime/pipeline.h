/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// MagpiePipeline: Magpie TTS encoder-decoder pipeline with optional CFG.
// Uses ITrtModule(encoder) + ITrtModule(decoder) + MagpieKvCache + ITrtModule(codec).

#include "families/magpie_tts/runtime/cuda_common.h"
#include "families/magpie_tts/runtime/inference_state.h"
#include "families/magpie_tts/runtime/kv_cache.h"
#include "families/magpie_tts/runtime/magpie_config.h"
#include "families/magpie_tts/runtime/speech_tasks.h"
#include "families/magpie_tts/runtime/tokenizer.h"
#include "plugin_helpers.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace trtmc {

class MagpiePipeline final : public IAudioGeneration,
                             public IStreamingAudioGeneration,
                             public internal::IModel {
  public:
    MagpiePipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<MagpieInferenceState> decoder_state,
                   std::unique_ptr<ITrtModule> codec,
                   std::unique_ptr<MagpieInferenceState> decoder_state_uncond,
                   std::vector<MagpieCudaBuffer> cross_k, std::vector<MagpieCudaBuffer> cross_v,
                   std::vector<MagpieCudaBuffer> cross_k_uncond,
                   std::vector<MagpieCudaBuffer> cross_v_uncond, MagpieCudaBuffer encoder_output,
                   MagpieCudaBuffer encoder_output_uncond, std::vector<float> audio_embed,
                   std::vector<float> text_embed, std::vector<float> context_embed,
                   std::vector<int32_t> context_lengths, MagpieTTSConfig config,
                   cudaStream_t stream, std::shared_ptr<ITokenizer> tokenizer = nullptr,
                   std::string model_id_str = "",
                   std::string primary = std::string(internal::ITextToSpeech::kTask),
                   std::optional<uint32_t> distributed_seed = std::nullopt);

    ~MagpiePipeline() override;
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override { return speech_.bindings(); }

    AudioResult generate_audio(const std::string& prompt,
                               const AudioGenerationConfig& cfg = {}) override;
    int32_t generate_audio_streaming(const std::string& prompt, const AudioGenerationConfig& cfg,
                                     AudioChunkCallback audio_callback,
                                     int32_t chunk_frames) override;

    // Optional second execution context of the decoder plan whose profile
    // accepts the whole baked speaker context in one call. Without it, or when
    // the context is longer than the profile allows, the context is prefilled
    // one frame at a time with the step decoder.
    void set_context_prefill_decoder(std::unique_ptr<ITrtModule> prefill_decoder);

    // Optional plan that maps the encoder output to the per-layer cross_k /
    // cross_v rows of a decoder plan built with projected cross K/V inputs.
    // It runs once per request into the cross_k/cross_v buffers. Without it the
    // decoder binds the raw encoder output and projects it in every step.
    void set_cross_kv_projector(std::unique_ptr<ITrtModule> cross_kv_projector);

  private:
    std::string primary_;
    MagpieSpeechTasks speech_;
    std::recursive_mutex generation_mutex_;
    bool generating_{false};
    void validate_text_ids(const std::vector<int32_t>& ids) const;
    struct DecoderLoopState {
        int32_t hidden{0};
        int32_t num_cb{0};
        int32_t cb_size{0};
        int32_t total_logits{0};
        bool use_cfg{false};
        bool use_gpu_kernels{false};
        bool use_gpu_greedy{false};
        bool use_gpu_sampling{false};
        bool use_cross_attn_tracking{false};
        int32_t estimated_frames{0};
        int32_t finished_limit{0};
        int32_t max_source_positions{0};
        int32_t text_consumed_threshold{1};
        bool text_consumed{false};
        int32_t frames_past_text_consumed{0};
        int32_t max_peak_pos{0};
        std::vector<float> logits;
        std::vector<float> embed_buf;
        std::vector<float> cb_embed;
        std::string error;
        double prof_prefill_ms{0.0};
        double prof_embed_ms{0.0};
        double prof_trt_step_ms{0.0};
        double prof_sample_ms{0.0};
    };

    // Streaming generation: calls audio_callback with PCM chunks as they're
    // produced. Each chunk is (samples_ptr, num_samples, sample_rate).
    // The callback is invoked from the generation thread. Returns total samples.
    int32_t generate_audio_streaming(const std::vector<int32_t>& text_ids, int32_t max_frames,
                                     AudioChunkCallback audio_callback, int32_t chunk_frames,
                                     int32_t request_seed);

    // --- Streaming helpers ---
    struct StreamingCodecState {
        int32_t num_cb{0};
        int32_t total_samples_output{0};
        int32_t total_frames{0};
        int32_t frames_at_last_flush{0};
    };

    bool streaming_decode_one_frame(DecoderLoopState& state, int32_t frame,
                                    std::vector<int32_t>& prev_decode_codes,
                                    std::vector<int32_t>& all_codes,
                                    StreamingCodecState& codec_state);
    void streaming_flush_codec(StreamingCodecState& codec_state,
                               const std::vector<int32_t>& all_codes,
                               const AudioChunkCallback& audio_callback, bool is_final);

    void run_encoder(const std::vector<int32_t>& text_ids);
    void compute_cross_kv();
    void bind_cross_kv();
    void compute_cross_kv_uncond();
    void bind_cross_kv_uncond();
    void bind_cross_inputs(ITrtModule& module, bool unconditional);
    void project_cross_kv(void* memory, std::vector<MagpieCudaBuffer>& cross_k,
                          std::vector<MagpieCudaBuffer>& cross_v);

    DecoderLoopState init_decoder_state() const;
    int32_t prefill_context(DecoderLoopState& state);
    std::vector<int32_t> run_decoder(int32_t max_frames);
    std::vector<float> run_codec(const std::vector<int32_t>& codes, int32_t num_frames);

    void run_decoder_step(const float* embed, int32_t embed_size, std::vector<float>& logits_out);
    void run_decoder_step_uncond(const float* embed, int32_t embed_size,
                                 std::vector<float>& logits_out);

    std::vector<int32_t> run_cpu_sampling_loop(DecoderLoopState& state, int32_t max_frames);
    void cpu_compute_frame_embed(DecoderLoopState& state, const std::vector<int32_t>& prev_codes);
    bool cpu_run_conditioned_step(DecoderLoopState& state, int32_t frame);
    bool cpu_sample_frame_codes(DecoderLoopState& state, std::vector<int32_t>& frame_codes,
                                bool& eos);

    // GPU greedy loop
    std::vector<int32_t> run_gpu_greedy_loop(DecoderLoopState& state, int32_t max_frames);
    bool gpu_greedy_frame_step(DecoderLoopState& state, int32_t frame,
                               MagpieCudaBuffer& d_eos_flag);

    // GPU sampling loop (top-k temperature sampling on device)
    std::vector<int32_t> run_gpu_sampling_loop(DecoderLoopState& state, int32_t max_frames);
    bool gpu_sampling_frame_step(DecoderLoopState& state, int32_t frame,
                                 MagpieCudaBuffer& d_eos_flag, std::vector<int32_t>& h_codes);

    // CFG passes
    bool run_cfg_uncond_pass_gpu(DecoderLoopState& state, int32_t frame);
    bool run_cfg_uncond_pass_cpu(DecoderLoopState& state, int32_t frame);

    void update_text_completion(DecoderLoopState& state, int32_t frame);
    bool check_finished_limit(DecoderLoopState& state, int32_t frame);

    // Attention prior management (monotonic alignment)
    void init_attention_prior();
    void reset_attention_prior();
    void update_attention_prior(int32_t frame);
    int32_t detect_attended_peak(const std::vector<float>& align, int32_t text_len);
    void construct_attention_prior(std::vector<float>& prior, int32_t best_pos, int32_t text_len);
    void upload_attention_prior();

    bool prefill_context_batched(DecoderLoopState& state, int32_t ctx_frames);
    bool prefill_context_sequential(DecoderLoopState& state, int32_t first_frame,
                                    int32_t ctx_frames);

    // Constructor helpers
    void upload_embeddings_to_gpu();
    void init_cross_attn_resources();
    void init_cfg_logit_buffers();

    void reset_rng_for_request(int32_t request_seed = -1);
    void ensure_cfg_resources();
    void run_cfg_encoder(const std::vector<int32_t>& text_ids);
    void log_decoder_profiling(const DecoderLoopState& state, int32_t ctx_frames,
                               int32_t gen_frames) const;
    void log_pipeline_profiling(int32_t num_frames, int32_t num_samples, double ms_encoder,
                                double ms_decoder, double ms_codec, double ms_total) const;
    void lookup_embed(const float* table, int32_t token_id, float* out) const;
    void sum_embeds(const float* a, const float* b, float* out) const;
    int32_t sample_top_k(const float* logits, int32_t vocab_size, float temperature, int32_t top_k);

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<MagpieInferenceState> decoder_state_;
    std::unique_ptr<ITrtModule> codec_;
    std::unique_ptr<ITrtModule> prefill_decoder_;
    std::unique_ptr<ITrtModule> cross_kv_projector_;

    std::unique_ptr<MagpieInferenceState> decoder_state_uncond_;

    std::vector<MagpieCudaBuffer> cross_k_, cross_v_;
    std::vector<MagpieCudaBuffer> cross_k_uncond_, cross_v_uncond_;
    MagpieCudaBuffer encoder_output_, encoder_output_uncond_;

    MagpieCudaBuffer cross_attn_weights_, cross_attn_weights_scratch_;
    bool has_cross_attn_output_{false};

    std::vector<float> audio_embed_, text_embed_, context_embed_;
    std::vector<int32_t> context_lengths_;

    MagpieCudaBuffer audio_embed_device_, context_embed_device_;
    MagpieCudaBuffer device_codes_, device_full_argmax_, device_prev_codes_;
    MagpieCudaBuffer device_all_codes_;
    MagpieCudaBuffer device_logits_cond_, device_logits_uncond_;

    // GPU sampling: host-generated random values uploaded per frame
    MagpieCudaBuffer device_rand_vals_{0};

    // Attention prior (monotonic alignment, NeMo inference)
    MagpieCudaBuffer attn_prior_device_{0};        // [1, 1, max_source_positions] prior input
    MagpieCudaBuffer alignment_weights_device_{0}; // alignment output (avg of layers 3-6)
    MagpieCudaBuffer alignment_scratch_device_{0}; // scratch for uncond pass
    bool has_attn_prior_{false};
    bool has_alignment_output_{false};
    int32_t last_attended_pos_{0};
    std::vector<int32_t> attended_count_; // per-position visit count

    cudaStream_t stream_;
    MagpieTTSConfig config_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;
    std::mt19937 rng_;
    int32_t text_length_{0};
};

} // namespace trtmc
