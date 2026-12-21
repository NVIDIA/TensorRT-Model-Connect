/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace trtmc::audioflamingo3 {

// Geometry of the decoder engine (runtime.json).
struct DecoderGeometry {
    int32_t hidden_size{0};
    int32_t vocab_size{0};
    int32_t num_layers{0};
    int32_t kv_dim{0};
    int32_t max_cache_length{0};
    int32_t prefill_chunk{0};
    DType dtype{DType::kBFloat16}; // audio rows and key/value cache storage
};

struct SamplingOptions {
    double temperature{1.0};
    int64_t top_k{1};
    double top_p{1.0};
    int64_t seed{-1};
};

// A prompt whose audio positions (use_audio[i] != 0) take, in order, the rows of `audio_rows`: a
// device buffer of [audio_row_count, hidden_size] in geometry.dtype.
struct DecoderPrompt {
    std::vector<int32_t> token_ids;
    std::vector<int32_t> use_audio;
    const void* audio_rows{nullptr};
    int64_t audio_row_count{0};
};

struct DecoderOutput {
    std::vector<int32_t> token_ids; // generated tokens, including a final EOS
    bool stopped{false};            // true when an EOS token ended generation
    double prefill_ms{0.0};
    double decode_ms{0.0};
};

// Picks the next token: greedy (argmax, first index on ties) when top_k is 1 or the temperature or
// top_p is 0; otherwise softmax(logits / temperature) restricted to the top_k and nucleus top_p
// tokens. `rng` advances.
int32_t sample_token(const std::vector<float>& logits, const SamplingOptions& sampling,
                     std::mt19937_64& rng);

class Decoder {
  public:
    Decoder(BackendDualProfileModules modules, DecoderGeometry geometry,
            std::vector<int32_t> eos_token_ids);

    DecoderOutput generate(const DecoderPrompt& prompt, const SamplingOptions& sampling,
                           int32_t max_new_tokens);
    const DecoderGeometry& geometry() const { return geometry_; }
    cudaStream_t stream() const { return stream_; }

  private:
    // Appends rows [position, position + count) of the prompt (or one generated token) and returns
    // the logits of the last row.
    const std::vector<float>& append(ITrtModule& engine, const int32_t* token_ids,
                                     const int32_t* use_audio, int32_t count, int32_t position,
                                     const DecoderPrompt* prompt);
    void stage_audio_rows(const int32_t* use_audio, int32_t count, int32_t position,
                          const DecoderPrompt& prompt);
    bool is_eos(int32_t token) const;

    std::unique_ptr<ITrtModule> prefill_;
    std::unique_ptr<ITrtModule> decode_;
    DecoderGeometry geometry_;
    std::vector<int32_t> eos_token_ids_;
    cudaStream_t stream_{nullptr};
    std::vector<DeviceTensor> cache_k_, cache_v_;
    DeviceTensor staging_;             // [prefill_chunk, hidden] audio rows of one call
    std::vector<int64_t> audio_index_; // prompt position -> audio row (-1 for text)
    std::vector<float> logits_;
};

} // namespace trtmc::audioflamingo3
