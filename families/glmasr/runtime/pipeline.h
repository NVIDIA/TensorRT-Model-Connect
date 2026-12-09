/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// GlmAsrPipeline: speech-to-text over an audio encoder plus a Llama decoder.
//
// The encoder engine turns one padded mel chunk into a fixed number of
// projected embeddings. Only the rows the real audio covers are spliced into
// the decoder prompt, replacing the audio placeholder tokens through the
// decoder's embed-input contract. There is no cross-attention.
//
// The prompt is replayed one token at a time so each placeholder position can
// carry its own projected frame. A batched prefill profile would be faster,
// but this family has no bundle configuration that emits one, so that path is
// deliberately absent rather than present and unexercised.

#include "families/glmasr/runtime/glmasr_config.h"
#include "families/glmasr/runtime/glmasr_prompt_plan.h"
#include "families/glmasr/runtime/inference_state.h"
#include "families/glmasr/runtime/kv_cache.h"
#include "families/glmasr/runtime/plugin_helpers.h"
#include "families/glmasr/runtime/tokenizer.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trtmc {

struct GlmAsrRunStats {
    int32_t prompt_tokens{0};
    int32_t audio_embeddings{0};
    int32_t decode_launches{0};
    int32_t encoder_launches{0};
};

class GlmAsrPipeline final : public internal::IModel, public internal::ISpeechTranscription {
  public:
    GlmAsrPipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<GlmAsrInferenceState> state, GlmAsrConfig config,
                   MelFilterbank mel_filterbank, cudaStream_t stream,
                   std::shared_ptr<ITokenizer> tokenizer = nullptr, std::string model_id_str = "",
                   std::unique_ptr<ITrtModule> prefill = nullptr);

    ~GlmAsrPipeline() override;

    const char* task() const noexcept override {
        return internal::ISpeechTranscription::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::SpeechTranscriptionRequest&, internal::ConfigView) override;

    const GlmAsrRunStats& run_stats() const { return stats_; }

  private:
    TextResult transcribe(const float*, int32_t num_samples, int32_t input_sample_rate,
                          int32_t max_output_tokens);
    std::mutex run_mutex_;
    std::uint64_t debug_step_index_{0};
    // Run the encoder over one padded mel chunk and return [max_audio_embeddings, size].
    std::vector<float> run_audio_encoder(const std::vector<float>& mel);

    // Encode every window and splice its valid embeddings: [sum(embeddings), size].
    std::vector<float> encode_audio_windows(const float* samples,
                                            const std::vector<glmasr::AudioWindow>& windows);

    // Prompt token ids the decoder consumes, with placeholders for the audio.
    std::vector<int32_t> tokenize_instruction() const;

    // audio_embed is one projected frame for an audio placeholder position,
    // or nullptr for an ordinary text token.
    int32_t run_decode_step(int32_t token_id, const float* audio_embed = nullptr);
    // Prefill the whole prompt (tokens and audio frames) in one launch of the
    // prefill context and return the first generated token.
    int32_t run_prefill(const std::vector<int32_t>& input_ids,
                        const std::vector<float>& audio_embeds, int32_t audio_offset,
                        int32_t num_audio_embeddings);
    std::vector<int32_t> run_decoder(const std::vector<int32_t>& input_ids,
                                     const std::vector<float>& audio_embeds, int32_t audio_offset,
                                     int32_t num_audio_embeddings, int32_t max_new_tokens);

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<GlmAsrInferenceState> state_;
    GlmAsrConfig config_;
    MelFilterbank mel_filterbank_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;
    GlmAsrRunStats stats_;
    // Prefill engine of split bundles: the whole prompt in one launch.
    std::unique_ptr<ITrtModule> prefill_;
    int32_t prefill_rows_{0};
};

} // namespace trtmc
