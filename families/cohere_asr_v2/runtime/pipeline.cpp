/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cohere_asr_v2/runtime/pipeline.h"

#include "families/cohere_asr_v2/runtime/frontend.h"
#include "families/cohere_asr_v2/runtime/text.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <numeric>
#include <stdexcept>
#include <string>

namespace trtmc::cohere_asr_v2 {
namespace {

using Clock = std::chrono::steady_clock;

const internal::ConfigField kFields[] = {
    {"max_output_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens per audio chunk (default: max_target_positions - prompt_length)."},
    {"transcript_mode", internal::ConfigKind::String, std::string_view("verbatim"),
     "Transcript style: 'verbatim' or 'clean'."},
    {"beam_size", internal::ConfigKind::I64, std::int64_t{1},
     "Greedy decoding requires beam_size == 1."},
    {"length_penalty", internal::ConfigKind::F64, 1.0,
     "Greedy decoding requires length_penalty == 1.0."},
    {"punctuation", internal::ConfigKind::Bool, true,
     "Checkpoint prompt always enables punctuation."},
    {"timestamps", internal::ConfigKind::Bool, false,
     "Word timestamps are outside speech_transcription."},
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void check_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("cohere_asr_v2: CUDA error during ") + context + ": " +
                                 cudaGetErrorString(status));
    }
}

void require_tensor_exact(const ITrtModule& mod, const std::string& name, bool is_input,
                          const std::vector<std::int64_t>& expected_shape, DType dtype) {
    const bool present = is_input ? mod.has_input(name) : mod.has_output(name);
    if (!present || mod.tensor_dtype(name) != dtype)
        throw std::runtime_error("cohere_asr_v2: unexpected engine tensor binding: " + name);
    const auto actual = mod.tensor_shape(name);
    if (actual != expected_shape)
        throw std::runtime_error("cohere_asr_v2: unexpected shape for engine tensor: " + name);
}

void require_dynamic_input(const ITrtModule& mod, const std::string& name, DType dtype,
                           const std::vector<std::int64_t>& min_req,
                           const std::vector<std::int64_t>& max_req, int dynamic_axis) {
    if (!mod.has_input(name) || mod.tensor_dtype(name) != dtype)
        throw std::runtime_error("cohere_asr_v2: unexpected engine tensor binding: " + name);
    const std::int32_t count = mod.optimization_profile_count();
    const std::int32_t idx = mod.profile_idx();
    if (count <= 0 || idx < 0 || idx >= count)
        throw std::runtime_error("cohere_asr_v2: missing optimization profile for " + name);
    const auto pmin = mod.input_profile_shape(name, idx, ProfileShapeSelector::kMin);
    const auto pmax = mod.input_profile_shape(name, idx, ProfileShapeSelector::kMax);
    const auto actual = mod.tensor_shape(name);
    if (pmin.size() != min_req.size() || pmax.size() != max_req.size() ||
        actual.size() != max_req.size())
        throw std::runtime_error("cohere_asr_v2: unexpected profile rank for " + name);
    for (std::size_t i = 0; i < min_req.size(); ++i) {
        if (pmin[i] <= 0 || pmax[i] < pmin[i])
            throw std::runtime_error("cohere_asr_v2: invalid profile bounds for " + name);
        if (static_cast<int>(i) == dynamic_axis) {
            if (pmin[i] > min_req[i] || pmax[i] != max_req[i])
                throw std::runtime_error("cohere_asr_v2: profile dynamic range mismatch for " +
                                         name);
            if (actual[i] < pmin[i] || actual[i] > pmax[i])
                throw std::runtime_error("cohere_asr_v2: initial input shape outside profile for " +
                                         name);
        } else {
            if (pmin[i] != min_req[i] || pmax[i] != max_req[i] || actual[i] != max_req[i])
                throw std::runtime_error("cohere_asr_v2: static dim mismatch for " + name);
        }
    }
}

void require_static_input(const ITrtModule& mod, const std::string& name, DType dtype,
                          const std::vector<std::int64_t>& shape) {
    require_dynamic_input(mod, name, dtype, shape, shape, -1);
}

std::int32_t argmax_finite(const float* logits, std::size_t count) {
    if (!logits || count == 0)
        throw std::runtime_error("cohere_asr_v2: empty logits buffer");
    if (!std::all_of(logits, logits + count, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("cohere_asr_v2: decoder produced non-finite logits");
    return static_cast<std::int32_t>(std::max_element(logits, logits + count) - logits);
}

void require_resolved_output(const TensorMap& outputs, const std::string& name,
                             const std::vector<std::int64_t>& expected_shape, DType expected_dt) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != expected_dt ||
        it->second.shape != expected_shape) {
        throw std::runtime_error(
            "cohere_asr_v2: resolved execution-context output shape mismatch for " + name);
    }
}

} // namespace

void validate_engine_bindings(const ITrtModule& encoder, const ITrtModule& decoder,
                              const RuntimeConfig& config) {
    if (!encoder.ok() || !decoder.ok())
        throw std::runtime_error("cohere_asr_v2: encoder or decoder engine failed to load");
    if (encoder.stream() != decoder.stream())
        throw std::runtime_error("cohere_asr_v2: encoder and decoder must share one CUDA stream");

    const auto cache_dt = config.cache_dtype;
    const std::vector<std::int64_t> max_cross_shape{config.num_layers, config.num_attention_heads,
                                                    config.max_enc_frames, config.head_dim};
    require_dynamic_input(encoder, "input_features", DType::kFloat32, {1, 3, config.num_mel_bins},
                          {1, config.frontend.max_mel_frames, config.num_mel_bins}, 1);
    require_static_input(encoder, "mel_length", DType::kInt32, {1});
    // Output allocation shapes are inferred by TensorRT at kMAX; exact match pins the subsampling
    // time stride.
    require_tensor_exact(encoder, "cross_k", false, max_cross_shape, cache_dt);
    require_tensor_exact(encoder, "cross_v", false, max_cross_shape, cache_dt);
    require_tensor_exact(encoder, "enc_length", false, {1}, DType::kInt32);

    const std::vector<std::int64_t> cache_shape{config.max_target_positions, config.num_layers,
                                                config.num_key_value_heads, config.head_dim};
    const std::vector<std::int64_t> max_new_kv_shape{config.prompt_length, config.num_layers,
                                                     config.num_key_value_heads, config.head_dim};
    require_dynamic_input(decoder, "input_ids", DType::kInt32, {1, 1}, {1, config.prompt_length},
                          1);
    require_dynamic_input(decoder, "position_ids", DType::kInt32, {1, 1}, {1, config.prompt_length},
                          1);
    require_dynamic_input(decoder, "cross_k", cache_dt,
                          {config.num_layers, config.num_attention_heads, 1, config.head_dim},
                          max_cross_shape, 2);
    require_dynamic_input(decoder, "cross_v", cache_dt,
                          {config.num_layers, config.num_attention_heads, 1, config.head_dim},
                          max_cross_shape, 2);
    require_static_input(decoder, "enc_length", DType::kInt32, {1});
    require_static_input(decoder, "cache_k", cache_dt, cache_shape);
    require_static_input(decoder, "cache_v", cache_dt, cache_shape);
    require_static_input(decoder, "past_length", DType::kInt32, {1});
    require_tensor_exact(decoder, "logits", false, {1, config.vocab_size}, DType::kFloat32);
    require_tensor_exact(decoder, "new_k", false, max_new_kv_shape, cache_dt);
    require_tensor_exact(decoder, "new_v", false, max_new_kv_shape, cache_dt);
}

void validate_resolved_output_shapes(ITrtModule& encoder, ITrtModule& decoder,
                                     const RuntimeConfig& config) {
    auto probe_encoder_length = [&](std::int32_t probe_mel) -> std::vector<std::int64_t> {
        const std::int32_t probe_valid_mel = std::max<std::int32_t>(probe_mel - 1, 1);
        const std::int64_t expected_t_enc = subsampled_length(probe_mel, config.subsampling_factor);
        const std::int64_t expected_valid_enc =
            subsampled_length(probe_valid_mel, config.subsampling_factor);

        std::vector<float> zero_mel(static_cast<std::size_t>(probe_mel) *
                                        static_cast<std::size_t>(config.num_mel_bins),
                                    0.0F);
        std::int32_t mel_len_val = probe_valid_mel;
        TensorMap enc_in;
        enc_in["input_features"] =
            Tensor{zero_mel.data(), {1, probe_mel, config.num_mel_bins}, DType::kFloat32};
        enc_in["mel_length"] = Tensor{&mel_len_val, {1}, DType::kInt32};

        const TensorMap enc_out = encoder.forward(enc_in);
        const std::vector<std::int64_t> probe_cross_shape{
            config.num_layers, config.num_attention_heads, expected_t_enc, config.head_dim};
        require_resolved_output(enc_out, "cross_k", probe_cross_shape, config.cache_dtype);
        require_resolved_output(enc_out, "cross_v", probe_cross_shape, config.cache_dtype);
        require_resolved_output(enc_out, "enc_length", {1}, DType::kInt32);
        const auto* enc_len_ptr = static_cast<const std::int32_t*>(enc_out.at("enc_length").data);
        if (!enc_len_ptr || *enc_len_ptr != expected_valid_enc)
            throw std::runtime_error(
                "cohere_asr_v2: encoder enc_length probe disagreed with mel_length");
        return probe_cross_shape;
    };

    const std::int32_t min_probe_mel = std::min<std::int32_t>(config.frontend.max_mel_frames, 3);
    auto probe_cross_shape = probe_encoder_length(min_probe_mel);
    const std::int32_t mid_probe_mel =
        std::min<std::int32_t>(config.frontend.max_mel_frames, config.subsampling_factor + 2);
    if (mid_probe_mel > min_probe_mel)
        probe_cross_shape = probe_encoder_length(mid_probe_mel);

    void* ck_ptr = encoder.device_ptr("cross_k");
    void* cv_ptr = encoder.device_ptr("cross_v");
    void* el_ptr = encoder.device_ptr("enc_length");
    if (!ck_ptr || !cv_ptr || !el_ptr)
        throw std::runtime_error("cohere_asr_v2: encoder did not expose cross K/V buffers");
    decoder.bind_external("cross_k", ck_ptr, probe_cross_shape);
    decoder.bind_external("cross_v", cv_ptr, probe_cross_shape);
    decoder.bind_external("enc_length", el_ptr, {1});

    auto probe_decoder_step = [&](std::int32_t step_len, std::int32_t past_len_val) {
        std::vector<std::int32_t> ids(static_cast<std::size_t>(step_len), config.prompt_ids.pad_id);
        std::vector<std::int32_t> pos(static_cast<std::size_t>(step_len));
        std::iota(pos.begin(), pos.end(), past_len_val);
        TensorMap dec_in;
        dec_in["input_ids"] = Tensor{ids.data(), {1, step_len}, DType::kInt32};
        dec_in["position_ids"] = Tensor{pos.data(), {1, step_len}, DType::kInt32};
        dec_in["past_length"] = Tensor{&past_len_val, {1}, DType::kInt32};
        const TensorMap dec_out = decoder.forward(dec_in);
        const std::vector<std::int64_t> expected_new_kv{
            step_len, config.num_layers, config.num_key_value_heads, config.head_dim};
        require_resolved_output(dec_out, "logits", {1, config.vocab_size}, DType::kFloat32);
        require_resolved_output(dec_out, "new_k", expected_new_kv, config.cache_dtype);
        require_resolved_output(dec_out, "new_v", expected_new_kv, config.cache_dtype);
    };
    probe_decoder_step(1, 0);
    probe_decoder_step(config.prompt_length, 0);
}

CohereAsrV2Pipeline::CohereAsrV2Pipeline(std::unique_ptr<ITrtModule> encoder,
                                         std::unique_ptr<ITrtModule> decoder, RuntimeConfig config,
                                         std::vector<float> mel_filters)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), config_(std::move(config)),
      mel_filters_(std::move(mel_filters)) {
    if (!encoder_ || !decoder_)
        throw std::runtime_error("cohere_asr_v2: encoder or decoder engine failed to load");

    const std::size_t expected_filters = static_cast<std::size_t>(config_.frontend.feature_size) *
                                         static_cast<std::size_t>(config_.frontend.n_fft / 2 + 1);
    if (mel_filters_.size() != expected_filters)
        throw std::runtime_error("cohere_asr_v2: mel filterbank size mismatch");
    if (config_.pieces.size() != static_cast<std::size_t>(config_.vocab_size))
        throw std::runtime_error("cohere_asr_v2: vocabulary size mismatch");

    validate_engine_bindings(*encoder_, *decoder_, config_);

    const auto cache_dt = config_.cache_dtype;
    const std::vector<std::int64_t> cache_shape{config_.max_target_positions, config_.num_layers,
                                                config_.num_key_value_heads, config_.head_dim};

    const auto stream = decoder_->stream();
    cache_k_ = DeviceTensor::zeros(cache_shape, cache_dt, stream);
    cache_v_ = DeviceTensor::zeros(cache_shape, cache_dt, stream);
    if (!cache_k_.ok() || !cache_v_.ok())
        throw std::runtime_error("cohere_asr_v2: GPU buffer allocation failed");

    prompt_positions_.resize(static_cast<std::size_t>(config_.prompt_length));
    std::iota(prompt_positions_.begin(), prompt_positions_.end(), 0);
    check_cuda(cudaStreamSynchronize(stream), "init sync");

    decoder_->bind_external("cache_k", cache_k_.data(), cache_k_.shape());
    decoder_->bind_external("cache_v", cache_v_.data(), cache_v_.shape());
    validate_resolved_output_shapes(*encoder_, *decoder_, config_);

    kv_step_bytes_ = static_cast<std::size_t>(config_.num_layers) *
                     static_cast<std::size_t>(config_.num_key_value_heads) *
                     static_cast<std::size_t>(config_.head_dim) * dtype_size(cache_dt);
}

std::vector<internal::TaskInstance> CohereAsrV2Pipeline::task_bindings() {
    return {internal::bind<internal::ISpeechTranscription>(*this, kFields)};
}

void CohereAsrV2Pipeline::sync_module(ITrtModule& mod) {
    try {
        mod.sync();
    } catch (...) {
        stream_unusable_ = true;
        throw;
    }
}

std::vector<std::int32_t>
CohereAsrV2Pipeline::transcribe_chunk(const float* samples, std::size_t num_samples,
                                      const std::vector<std::int32_t>& prompt_ids,
                                      std::int32_t max_output_tokens) {
    const auto stream = decoder_->stream();
    MelFeatures mel = extract_mel_features(samples, num_samples, config_.frontend, mel_filters_);

    try {
        std::int32_t valid_frames = mel.valid_frames;
        TensorMap enc_in;
        enc_in["input_features"] =
            Tensor{mel.data.data(), {1, mel.num_frames, config_.num_mel_bins}, DType::kFloat32};
        enc_in["mel_length"] = Tensor{&valid_frames, {1}, DType::kInt32};

        const TensorMap enc_out = encoder_->forward(enc_in);

        const std::int64_t t_enc = subsampled_length(mel.num_frames, config_.subsampling_factor);
        const std::int64_t expected_valid_enc =
            subsampled_length(mel.valid_frames, config_.subsampling_factor);
        if (t_enc < 1 || t_enc > config_.max_enc_frames || expected_valid_enc < 1 ||
            expected_valid_enc > t_enc)
            throw std::runtime_error("cohere_asr_v2: invalid encoder cross K/V length");

        const std::vector<std::int64_t> cross_shape{config_.num_layers, config_.num_attention_heads,
                                                    t_enc, config_.head_dim};
        require_resolved_output(enc_out, "cross_k", cross_shape, config_.cache_dtype);
        require_resolved_output(enc_out, "cross_v", cross_shape, config_.cache_dtype);
        require_resolved_output(enc_out, "enc_length", {1}, DType::kInt32);
        const auto* enc_len_ptr = static_cast<const std::int32_t*>(enc_out.at("enc_length").data);
        if (!enc_len_ptr || *enc_len_ptr != expected_valid_enc || *enc_len_ptr < 1 ||
            *enc_len_ptr > t_enc)
            throw std::runtime_error("cohere_asr_v2: encoder enc_length disagrees with mel_length");

        void* ck_ptr = encoder_->device_ptr("cross_k");
        void* cv_ptr = encoder_->device_ptr("cross_v");
        void* el_ptr = encoder_->device_ptr("enc_length");
        if (!ck_ptr || !cv_ptr || !el_ptr)
            throw std::runtime_error("cohere_asr_v2: encoder did not return cross K/V tensors");

        decoder_->bind_external("cross_k", ck_ptr, cross_shape);
        decoder_->bind_external("cross_v", cv_ptr, cross_shape);
        decoder_->bind_external("enc_length", el_ptr, {1});

        check_cuda(cudaMemsetAsync(cache_k_.data(), 0, cache_k_.nbytes(), stream), "zero cache_k");
        check_cuda(cudaMemsetAsync(cache_v_.data(), 0, cache_v_.nbytes(), stream), "zero cache_v");

        auto run_decoder_step = [&](const std::int32_t* ids_ptr, const std::int32_t* pos_ptr,
                                    std::int32_t step_len, std::int32_t past_len_val,
                                    void*& new_k_ptr, void*& new_v_ptr) -> std::int32_t {
            if (step_len < 1 || step_len > config_.prompt_length)
                throw std::runtime_error("cohere_asr_v2: invalid decoder step length");
            TensorMap dec_in;
            dec_in["input_ids"] =
                Tensor{const_cast<std::int32_t*>(ids_ptr), {1, step_len}, DType::kInt32};
            dec_in["position_ids"] =
                Tensor{const_cast<std::int32_t*>(pos_ptr), {1, step_len}, DType::kInt32};
            dec_in["past_length"] = Tensor{&past_len_val, {1}, DType::kInt32};

            const TensorMap dec_out = decoder_->forward(dec_in);
            const std::vector<std::int64_t> expected_new_kv{
                step_len, config_.num_layers, config_.num_key_value_heads, config_.head_dim};
            require_resolved_output(dec_out, "logits", {1, config_.vocab_size}, DType::kFloat32);
            require_resolved_output(dec_out, "new_k", expected_new_kv, config_.cache_dtype);
            require_resolved_output(dec_out, "new_v", expected_new_kv, config_.cache_dtype);

            new_k_ptr = decoder_->device_ptr("new_k");
            new_v_ptr = decoder_->device_ptr("new_v");
            if (!new_k_ptr || !new_v_ptr)
                throw std::runtime_error("cohere_asr_v2: decoder output buffer missing");

            const auto* logits_data = static_cast<const float*>(dec_out.at("logits").data);
            return argmax_finite(logits_data, static_cast<std::size_t>(config_.vocab_size));
        };

        // Prefill prompt (S = 6, past_length = 0)
        void* new_k_ptr = nullptr;
        void* new_v_ptr = nullptr;
        std::int32_t next_id = run_decoder_step(prompt_ids.data(), prompt_positions_.data(),
                                                config_.prompt_length, 0, new_k_ptr, new_v_ptr);

        std::vector<std::int32_t> generated;
        generated.reserve(static_cast<std::size_t>(max_output_tokens));
        if (next_id == config_.prompt_ids.eos_id)
            return generated;
        generated.push_back(next_id);

        const std::size_t prefill_kv_bytes =
            static_cast<std::size_t>(config_.prompt_length) * kv_step_bytes_;
        if (prefill_kv_bytes > cache_k_.nbytes() || prefill_kv_bytes > cache_v_.nbytes())
            throw std::runtime_error("cohere_asr_v2: prefill KV copy exceeds cache capacity");
        check_cuda(cudaMemcpyAsync(cache_k_.data(), new_k_ptr, prefill_kv_bytes,
                                   cudaMemcpyDeviceToDevice, stream),
                   "update cache_k after prefill");
        check_cuda(cudaMemcpyAsync(cache_v_.data(), new_v_ptr, prefill_kv_bytes,
                                   cudaMemcpyDeviceToDevice, stream),
                   "update cache_v after prefill");
        sync_module(*decoder_);

        // Autoregressive greedy decode (S = 1)
        for (std::int32_t step = 1; step < max_output_tokens; ++step) {
            const std::int32_t past_len = config_.prompt_length + step - 1;
            next_id = run_decoder_step(&next_id, &past_len, 1, past_len, new_k_ptr, new_v_ptr);
            if (next_id == config_.prompt_ids.eos_id)
                break;
            generated.push_back(next_id);

            if (step + 1 < max_output_tokens && past_len + 1 < config_.max_target_positions) {
                const std::size_t byte_offset = static_cast<std::size_t>(past_len) * kv_step_bytes_;
                if (byte_offset + kv_step_bytes_ > cache_k_.nbytes() ||
                    byte_offset + kv_step_bytes_ > cache_v_.nbytes())
                    throw std::runtime_error(
                        "cohere_asr_v2: decode KV copy exceeds cache capacity");
                check_cuda(cudaMemcpyAsync(static_cast<char*>(cache_k_.data()) + byte_offset,
                                           new_k_ptr, kv_step_bytes_, cudaMemcpyDeviceToDevice,
                                           stream),
                           "update cache_k");
                check_cuda(cudaMemcpyAsync(static_cast<char*>(cache_v_.data()) + byte_offset,
                                           new_v_ptr, kv_step_bytes_, cudaMemcpyDeviceToDevice,
                                           stream),
                           "update cache_v");
                sync_module(*decoder_);
            }
        }

        return generated;
    } catch (...) {
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            stream_unusable_ = true;
        throw;
    }
}

TextResult CohereAsrV2Pipeline::run(const internal::SpeechTranscriptionRequest& request,
                                    internal::ConfigView options) {
    using internal::config_get;
    internal::validate_config(kFields, options);

    const std::int64_t max_new_capacity =
        static_cast<std::int64_t>(config_.max_target_positions - config_.prompt_length);
    const std::int64_t max_output_tokens =
        config_get<std::int64_t>(options, kFields, "max_output_tokens").value_or(max_new_capacity);
    const auto transcript_mode = *config_get<std::string_view>(options, kFields, "transcript_mode");
    const auto beam_size = *config_get<std::int64_t>(options, kFields, "beam_size");
    const auto length_penalty = *config_get<double>(options, kFields, "length_penalty");
    const auto punctuation = *config_get<bool>(options, kFields, "punctuation");
    const auto timestamps = *config_get<bool>(options, kFields, "timestamps");

    if (max_output_tokens < 1 || max_output_tokens > max_new_capacity) {
        throw internal::ConfigError("cohere_asr_v2: max_output_tokens must be in [1, " +
                                    std::to_string(max_new_capacity) + "]");
    }
    if (transcript_mode != "verbatim" && transcript_mode != "clean") {
        throw internal::ConfigError("cohere_asr_v2: transcript_mode must be 'verbatim' or 'clean'");
    }
    if (beam_size != 1 || length_penalty != 1.0 || !punctuation || timestamps) {
        throw internal::ConfigError(
            "cohere_asr_v2 supports greedy punctuated transcription without word timestamps");
    }

    const auto& audio = request.audio;
    if (!audio.samples.data() || audio.samples.empty())
        throw std::invalid_argument("cohere_asr_v2 requires non-empty float32 PCM audio");
    if (audio.channels != 1)
        throw std::invalid_argument("cohere_asr_v2 requires mono (1-channel) audio");
    const auto rate =
        audio.sample_rate.value_or(static_cast<std::uint32_t>(config_.frontend.sampling_rate));
    if (static_cast<std::int32_t>(rate) != config_.frontend.sampling_rate) {
        throw std::invalid_argument("cohere_asr_v2 requires " +
                                    std::to_string(config_.frontend.sampling_rate) + " Hz audio");
    }
    for (std::size_t i = 0; i < audio.samples.size(); ++i) {
        if (!std::isfinite(audio.samples[i]))
            throw std::invalid_argument("cohere_asr_v2: audio contains a non-finite sample");
    }

    const auto prompt_ids =
        build_prompt_ids(config_.prompt_ids, request.source_language, transcript_mode);
    const auto chunks =
        split_audio_chunks_energy(audio.samples.data(), audio.samples.size(), config_.frontend);

    std::lock_guard<std::mutex> lock(mutex_);
    if (stream_unusable_ || !encoder_->ok() || !decoder_->ok())
        throw std::runtime_error(
            "cohere_asr_v2: pipeline is unusable after a previous CUDA stream failure");
    const auto t0 = Clock::now();
    std::vector<std::string> chunk_texts;
    chunk_texts.reserve(chunks.size());
    std::vector<std::int32_t> all_ids;

    for (const auto& [start, end] : chunks) {
        const auto ids = transcribe_chunk(audio.samples.data() + start, end - start, prompt_ids,
                                          static_cast<std::int32_t>(max_output_tokens));
        chunk_texts.push_back(decode_pieces(ids, config_));
        all_ids.insert(all_ids.end(), ids.begin(), ids.end());
    }
    const auto t1 = Clock::now();

    TextResult result;
    result.text = reassemble_chunks(chunk_texts, request.source_language);
    result.token_ids = std::move(all_ids);
    result.decode_ms = elapsed_ms(t0, t1);
    return result;
}

} // namespace trtmc::cohere_asr_v2
