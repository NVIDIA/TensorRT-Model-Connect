/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/glmasr/runtime/pipeline.h"

#include "families/glmasr/runtime/glmasr_mel_spectrogram.h"
#include "families/glmasr/runtime/glmasr_prompt_plan.h"
#include "families/glmasr/runtime/kv_cache.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace trtmc {

namespace {

// The next decode step would store one more K/V row. A full cache ends the
// transcript, as max_new_tokens does, instead of dropping the audio prompt.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const GlmAsrInferenceState& state) {
    const int32_t max_length = state.max_length();
    return max_length >= 0 && state.position() >= max_length;
}

std::vector<float> resample_linear(const float* samples, int32_t count, int32_t from_rate,
                                   int32_t to_rate) {
    if (from_rate <= 0 || to_rate <= 0 || count <= 0)
        return {};
    const auto out_count =
        static_cast<int32_t>((static_cast<int64_t>(count) * to_rate) / from_rate);
    std::vector<float> out(static_cast<std::size_t>(std::max(1, out_count)));
    for (int32_t i = 0; i < out_count; ++i) {
        const float pos = static_cast<float>(i) * from_rate / to_rate;
        const auto left = static_cast<int32_t>(std::min<double>(count - 1, pos));
        const auto right = std::min(count - 1, left + 1);
        const float frac = pos - left;
        out[static_cast<std::size_t>(i)] = samples[left] * (1.0F - frac) + samples[right] * frac;
    }
    return out;
}

// Pick the highest-scoring vocabulary entry from a logits output. Bounded by
// the tensor's own element count, not the runtime-declared vocab_size: the
// engine's actual output width is w_out.shape[1] from the checkpoint, which
// can differ from config.vocab_size (see standard_decoder_builder.py).
int32_t host_argmax_logits(const TensorMap& outputs, int32_t vocab_size) {
    const auto found = outputs.find("logits");
    if (found == outputs.end() || found->second.data == nullptr)
        return -1;
    const auto* logits = static_cast<const float*>(found->second.data);
    const auto limit = std::min<int32_t>(vocab_size, static_cast<int32_t>(found->second.numel()));
    if (limit <= 0)
        return -1;
    int32_t best = 0;
    float best_value = logits[0];
    for (int32_t index = 1; index < limit; ++index) {
        if (logits[index] > best_value) {
            best_value = logits[index];
            best = index;
        }
    }
    return best;
}

} // namespace

GlmAsrPipeline::GlmAsrPipeline(std::unique_ptr<ITrtModule> encoder,
                               std::unique_ptr<ITrtModule> decoder,
                               std::unique_ptr<GlmAsrInferenceState> state, GlmAsrConfig config,
                               MelFilterbank mel_filterbank, cudaStream_t stream,
                               std::shared_ptr<ITokenizer> tokenizer, std::string model_id_str,
                               std::unique_ptr<ITrtModule> prefill)
    : encoder_(std::move(encoder)), decoder_(std::move(decoder)), state_(std::move(state)),
      config_(std::move(config)), mel_filterbank_(std::move(mel_filterbank)), stream_(stream),
      tokenizer_(std::move(tokenizer)), model_id_(std::move(model_id_str)),
      prefill_(std::move(prefill)) {
    if (prefill_) {
        if (!prefill_->ok() || dynamic_cast<GlmAsrKvCache*>(state_.get()) == nullptr)
            throw std::runtime_error("glmasr batched prefill needs a prefill context and KV cache");
        const auto rows = prefill_->input_profile_shape("token_id", prefill_->profile_idx(),
                                                        ProfileShapeSelector::kMax);
        if (rows.size() != 1 || rows[0] < 1)
            throw std::runtime_error("glmasr prefill context has an invalid token profile");
        prefill_rows_ = static_cast<int32_t>(std::min<int64_t>(rows[0], state_->max_length()));
    }
}

GlmAsrPipeline::~GlmAsrPipeline() = default;

std::vector<float> GlmAsrPipeline::run_audio_encoder(const std::vector<float>& mel) {
    const auto expected = static_cast<std::size_t>(config_.mel_num_bins) * config_.mel_length;
    std::vector<float> padded(expected, 0.0F);
    std::copy_n(mel.data(), std::min(mel.size(), expected), padded.data());

    // The encoder declares an FP32 mel input at every build precision, so no
    // conversion is needed here. The runtime's host-to-device copy is untyped.
    TensorMap inputs;
    inputs["mel_features"] =
        Tensor{padded.data(), {config_.mel_num_bins, config_.mel_length}, DType::kFloat32};

    ++stats_.encoder_launches;
    TensorMap outputs = encoder_->forward(inputs);
    const auto found = outputs.find("audio_embeddings");
    if (found == outputs.end() || found->second.data == nullptr)
        throw std::runtime_error("GlmAsrPipeline: encoder produced no audio_embeddings");

    // The encoder casts audio_embeddings back to FP32 before marking it.
    const auto count =
        static_cast<std::size_t>(config_.max_audio_embeddings) * config_.audio_embedding_size;
    std::vector<float> embeddings(count, 0.0F);
    std::memcpy(embeddings.data(), found->second.data, count * sizeof(float));
    return embeddings;
}

std::vector<float>
GlmAsrPipeline::encode_audio_windows(const float* samples,
                                     const std::vector<glmasr::AudioWindow>& windows) {
    const auto hidden = static_cast<std::size_t>(config_.audio_embedding_size);
    std::vector<float> embeddings;
    for (const auto& window : windows) {
        const glmasr::MelResult mel = glmasr::extract_mel_spectrogram(
            samples + window.offset, window.samples, mel_filterbank_.data.data(),
            mel_filterbank_.n_freq_bins, mel_filterbank_.n_mel_bins, config_.mel_n_fft,
            config_.mel_hop_length, config_.mel_chunk_length, config_.mel_sampling_rate);
        if (mel.data.empty())
            throw std::runtime_error("GlmAsrPipeline: audio window produced no mel frames");
        const auto encoded = run_audio_encoder(mel.data);
        const auto rows =
            static_cast<std::size_t>(std::min(window.embeddings, config_.max_audio_embeddings));
        embeddings.insert(embeddings.end(), encoded.begin(),
                          encoded.begin() + static_cast<std::ptrdiff_t>(rows * hidden));
    }
    return embeddings;
}

std::vector<int32_t> GlmAsrPipeline::tokenize_instruction() const {
    if (!tokenizer_)
        return {};
    return tokenizer_->encode(config_.transcription_prompt);
}

int32_t GlmAsrPipeline::run_decode_step(int32_t token_id, const float* audio_embed) {
    // Bisection aid: dump every debug_hidden_{layer} output at one decode
    // step, to localize a mismatch to a specific layer. Not part of the
    // normal path; inert unless the variable is set.
    TensorMap inputs;
    int32_t token = token_id;
    inputs["token_id"] = Tensor{&token, {1}, DType::kInt32};

    // The decode engine carries the embed-input contract too, so a placeholder
    // position substitutes its projected audio frame one token at a time.
    const auto hidden = config_.audio_embedding_size;
    std::vector<float> embed_row;
    float use_embed = 0.0F;
    if (decoder_->has_input("input_embed")) {
        embed_row.assign(static_cast<std::size_t>(hidden), 0.0F);
        if (audio_embed != nullptr) {
            std::copy_n(audio_embed, hidden, embed_row.data());
            use_embed = 1.0F;
        }
        inputs["input_embed"] = Tensor{embed_row.data(), {1, hidden}, DType::kFloat32};
        inputs["use_input_embed"] = Tensor{&use_embed, {1}, DType::kFloat32};
    }
    state_->prepare_step(inputs);

    ++stats_.decode_launches;
    TensorMap outputs = decoder_->forward(inputs);
    const auto step_index = debug_step_index_++;
    if (const char* dump_step = std::getenv("TRTMC_GLMASR_DUMP_LAYERS_STEP")) {
        const int target_step = std::atoi(dump_step);
        if (target_step >= 0 && step_index == static_cast<std::uint64_t>(target_step)) {
            const char* dir = std::getenv("TRTMC_GLMASR_DUMP_LAYERS_DIR");
            const std::string base = dir ? dir : "/tmp";
            for (const auto& [name, tensor] : outputs) {
                if ((name.rfind("debug_", 0) != 0 && name.rfind("present_k_", 0) != 0 &&
                     name.rfind("present_v_", 0) != 0) ||
                    tensor.data == nullptr)
                    continue;
                std::ofstream out(base + "/" + name + ".bin", std::ios::binary);
                out.write(static_cast<const char*>(tensor.data),
                          static_cast<std::streamsize>(tensor.nbytes()));
                std::cerr << "[glmasr] dump " << name << " ptr=" << tensor.data
                          << " nbytes=" << tensor.nbytes() << std::endl;
            }
            std::cerr << "[glmasr] dumped per-layer hidden states at step " << step_index
                      << std::endl;
        }
    }
    state_->advance();
    return host_argmax_logits(outputs, config_.vocab_size);
}

int32_t GlmAsrPipeline::run_prefill(const std::vector<int32_t>& input_ids,
                                    const std::vector<float>& audio_embeds, int32_t audio_offset,
                                    int32_t num_audio_embeddings) {
    const auto rows = static_cast<int32_t>(input_ids.size());
    const auto hidden = static_cast<std::size_t>(config_.audio_embedding_size);
    // Text rows keep their token embedding; placeholder rows take their frame.
    std::vector<float> embeds(static_cast<std::size_t>(rows) * hidden, 0.0F);
    std::vector<float> use_embed(static_cast<std::size_t>(rows), 0.0F);
    for (int32_t index = 0; index < rows; ++index) {
        const int64_t audio_index = static_cast<int64_t>(index) - audio_offset;
        if (audio_index < 0 || audio_index >= num_audio_embeddings)
            continue;
        std::copy_n(audio_embeds.data() + static_cast<std::size_t>(audio_index) * hidden, hidden,
                    embeds.data() + static_cast<std::size_t>(index) * hidden);
        use_embed[static_cast<std::size_t>(index)] = 1.0F;
    }
    std::vector<int32_t> tokens = input_ids;
    TensorMap inputs;
    inputs["token_id"] = Tensor{tokens.data(), {rows}, DType::kInt32};
    inputs["input_embed"] =
        Tensor{embeds.data(), {rows, static_cast<int64_t>(hidden)}, DType::kFloat32};
    inputs["use_input_embed"] = Tensor{use_embed.data(), {rows}, DType::kFloat32};
    auto* kv = static_cast<GlmAsrKvCache*>(state_.get());
    kv->bind_cache_inputs(*prefill_);
    state_->prepare_step(inputs, rows);

    ++stats_.decode_launches;
    TensorMap outputs = prefill_->forward(inputs);
    std::vector<const void*> keys(static_cast<std::size_t>(kv->num_layers()));
    std::vector<const void*> values(keys.size());
    for (std::size_t layer = 0; layer < keys.size(); ++layer) {
        const auto suffix = "_" + std::to_string(layer);
        keys[layer] = prefill_->device_ptr("present_k" + suffix);
        values[layer] = prefill_->device_ptr("present_v" + suffix);
        if (keys[layer] == nullptr || values[layer] == nullptr)
            throw std::runtime_error("glmasr prefill context has no present K/V output");
    }
    kv->append_prefill_kv(keys, values, rows);
    return host_argmax_logits(outputs, config_.vocab_size);
}

std::vector<int32_t> GlmAsrPipeline::run_decoder(const std::vector<int32_t>& input_ids,
                                                 const std::vector<float>& audio_embeds,
                                                 int32_t audio_offset, int32_t num_audio_embeddings,
                                                 int32_t max_new_tokens) {
    if (input_ids.empty() || max_new_tokens <= 0)
        return {};

    state_->reset();
    state_->set_prompt_length(static_cast<int32_t>(input_ids.size()));
    state_->bind_to(*decoder_);

    int32_t next_token = -1;
    const auto hidden = static_cast<std::size_t>(config_.audio_embedding_size);
    if (prefill_ && static_cast<int64_t>(input_ids.size()) <= prefill_rows_) {
        next_token = run_prefill(input_ids, audio_embeds, audio_offset, num_audio_embeddings);
    } else {
        // Replay the prompt one token at a time, feeding each placeholder position
        // its projected audio frame through the decoder's embed-input contract.
        for (std::size_t index = 0; index < input_ids.size(); ++index) {
            const auto audio_index = static_cast<int64_t>(index) - audio_offset;
            const bool is_audio = audio_index >= 0 && audio_index < num_audio_embeddings;
            const float* embed =
                is_audio ? audio_embeds.data() + static_cast<std::size_t>(audio_index) * hidden
                         : nullptr;
            next_token = run_decode_step(input_ids[index], embed);
        }
    }
    state_->mark_prefill_complete();

    std::vector<int32_t> generated;
    generated.reserve(static_cast<std::size_t>(max_new_tokens));
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        if (next_token < 0)
            break;
        generated.push_back(next_token);
        // Keep the generated stop token in the result, as Native does. The
        // tokenizer hides special tokens from text; work counts include EOS.
        if (config_.is_eos_token(next_token))
            break;
        // The last requested token is never fed back: its logits would go
        // unread, and the step would need one more cache row.
        if (step + 1 == max_new_tokens || kv_cache_full(*state_))
            break;
        next_token = run_decode_step(next_token);
    }
    return generated;
}

namespace {
const internal::ConfigField fields[] = {
    {"max_output_tokens", internal::ConfigKind::I64, std::int64_t{224},
     "Maximum greedy transcript tokens. The prompt and output must fit the bundle cache."},
};
} // namespace

std::vector<internal::TaskInstance> GlmAsrPipeline::task_bindings() {
    return {internal::bind<internal::ISpeechTranscription>(*this, fields)};
}

TextResult GlmAsrPipeline::run(const internal::SpeechTranscriptionRequest& input,
                               internal::ConfigView options) {
    internal::validate_config(fields, options);
    const auto limit = *internal::config_get<std::int64_t>(options, fields, "max_output_tokens");
    constexpr auto max_count = std::numeric_limits<int32_t>::max();
    if (limit < 1 || limit > max_count ||
        (config_.max_cache_length > 0 && limit >= config_.max_cache_length))
        throw internal::ConfigError("GLM-ASR output token limit must fit the bundle cache");
    if (input.source_language)
        throw std::invalid_argument("GLM-ASR infers the language from the audio");
    const auto& audio = input.audio;
    const auto rate = audio.sample_rate.value_or(config_.mel_sampling_rate);
    if (!rate || rate > max_count || audio.channels != 1 || audio.samples.empty() ||
        audio.samples.size() > max_count || !audio.samples.data() ||
        reinterpret_cast<std::uintptr_t>(audio.samples.data()) % alignof(float) != 0)
        throw std::invalid_argument(
            "GLM-ASR requires nonempty mono PCM and a positive sample rate");
    const auto count = static_cast<int32_t>(audio.samples.size());
    const auto resampled = static_cast<int64_t>(count) * config_.mel_sampling_rate / rate;
    if (resampled > max_count)
        throw std::invalid_argument("GLM-ASR resampled audio exceeds the supported sample count");
    // The decoder needs a placeholder for each merged group of acoustic frames.
    // Reject clips that cannot fit even before counting prompt control tokens.
    const auto frames = glmasr::processor_frames_for_samples(static_cast<int32_t>(resampled),
                                                             config_.mel_hop_length);
    if (config_.max_cache_length > 0 &&
        static_cast<int64_t>(glmasr::audio_embedding_count(frames, config_.audio_merge_factor)) +
                limit >
            config_.max_cache_length)
        throw internal::ConfigError("GLM-ASR audio and output exceed the bundle cache");
    if (!std::all_of(audio.samples.begin(), audio.samples.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("GLM-ASR PCM must contain only finite values");
    std::lock_guard<std::mutex> lock(run_mutex_);
    return transcribe(audio.samples.data(), count, static_cast<int32_t>(rate),
                      static_cast<int32_t>(limit));
}

TextResult GlmAsrPipeline::transcribe(const float* audio_samples, int32_t num_samples,
                                      int32_t input_sample_rate, int32_t max_new_tokens) {
    stats_ = {};

    const float* samples = audio_samples;
    int32_t sample_count = num_samples;
    std::vector<float> resampled;
    if (input_sample_rate > 0 && input_sample_rate != config_.mel_sampling_rate) {
        resampled = resample_linear(audio_samples, num_samples, input_sample_rate,
                                    config_.mel_sampling_rate);
        samples = resampled.data();
        sample_count = static_cast<int32_t>(resampled.size());
    }

    if (mel_filterbank_.data.empty())
        throw std::runtime_error("GlmAsrPipeline: bundle carries no mel filterbank");

    // GlmAsrProcessor splits the audio into chunk_length windows, encodes each
    // window as its own padded chunk, and splices the windows' valid
    // embeddings in order. Its placeholder count comes from the windows'
    // summed feature-mask frames, not from the centered STFT frame count.
    const auto windows = glmasr::plan_audio_windows(
        sample_count, config_.mel_chunk_length, config_.mel_sampling_rate, config_.mel_hop_length,
        config_.audio_merge_factor);
    if (windows.empty())
        return TextResult{"", {}};
    const int32_t num_audio_embeddings =
        glmasr::audio_placeholder_count(windows, config_.audio_merge_factor);

    // Bisection aid: inject a reference implementation's audio embeddings in
    // place of this engine's own, to separate an audio-encoder fault from a
    // decoder fault. Not part of the normal path; never touched unless the
    // variable is set.
    std::vector<float> audio_embeds;
    if (const char* injected = std::getenv("TRTMC_GLMASR_AUDIO_EMBEDS")) {
        std::ifstream in(injected, std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("cannot read TRTMC_GLMASR_AUDIO_EMBEDS");
        const auto bytes = static_cast<std::size_t>(in.tellg());
        in.seekg(0);
        audio_embeds.resize(bytes / sizeof(float));
        in.read(reinterpret_cast<char*>(audio_embeds.data()), static_cast<std::streamsize>(bytes));
        std::cerr << "[glmasr] injected audio embeddings: " << audio_embeds.size() << " floats\n";
    } else {
        audio_embeds = encode_audio_windows(samples, windows);
    }

    // The prompt may only reference embeddings the encoder actually produced.
    GlmAsrConfig plan_config = config_;
    plan_config.max_audio_embeddings = static_cast<int32_t>(
        audio_embeds.size() / static_cast<std::size_t>(config_.audio_embedding_size));
    const auto plan =
        glmasr::build_prompt_plan(plan_config, tokenize_instruction(), num_audio_embeddings);
    stats_.prompt_tokens = static_cast<int32_t>(plan.input_ids.size());
    stats_.audio_embeddings = plan.num_audio_embeddings;

    // One placeholder per audio embedding means the prompt grows with the
    // clip. The dense cache must hold the prompt and every generated token;
    // refuse a request it cannot hold instead of returning a truncated or
    // degenerate transcript, and name the numbers the caller needs.
    const int32_t new_tokens = max_new_tokens;
    if (config_.max_cache_length > 0 &&
        static_cast<int64_t>(stats_.prompt_tokens) + new_tokens > config_.max_cache_length) {
        throw internal::ConfigError(
            "GLM-ASR audio needs a " + std::to_string(stats_.prompt_tokens) +
            "-token prompt plus up to " + std::to_string(new_tokens) +
            " generated tokens, which exceeds the bundle's KV cache length of " +
            std::to_string(config_.max_cache_length) +
            "; rebuild with a larger max_sequence_length or shorten the audio");
    }

    const std::vector<int32_t> generated = run_decoder(
        plan.input_ids, audio_embeds, plan.audio_offset, plan.num_audio_embeddings, new_tokens);

    // TRTMC_GLMASR_DEBUG reports how the audio mapped onto the prompt, which is
    // what to check first when a transcript comes back empty or truncated.
    if (std::getenv("TRTMC_GLMASR_DEBUG") != nullptr) {
        std::cerr << "[glmasr] prompt_tokens=" << stats_.prompt_tokens
                  << " audio_embeddings=" << stats_.audio_embeddings
                  << " audio_offset=" << plan.audio_offset
                  << " decode_launches=" << stats_.decode_launches
                  << " generated=" << generated.size() << std::endl;
        std::cerr << "[glmasr] generated token ids:";
        for (const auto token : generated)
            std::cerr << ' ' << token;
        std::cerr << std::endl;
    }

    std::string text;
    if (tokenizer_ && !generated.empty())
        text = tokenizer_->decode(generated);
    return TextResult{std::move(text), generated};
}

} // namespace trtmc
