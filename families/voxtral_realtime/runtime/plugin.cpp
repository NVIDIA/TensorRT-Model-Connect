/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/voxtral_realtime/runtime/frontend.h"
#include "families/voxtral_realtime/runtime/text.h"
#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::voxtral_realtime {
namespace {

using Clock = std::chrono::steady_clock;
using internal::ISpeechTranscription;
constexpr auto kBf16 = DType::kBFloat16;
constexpr std::size_t kBf16Bytes = 2;
constexpr std::uint16_t kMaskedScore = 0xff80;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum generated tokens within the recording's audio rows"},
};

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Config {
    int32_t capacity, sample_rate, fft, hop, mels, frames_per_token, left, right;
    int32_t eos, special, width, vocabulary_size, layers, cache_width;
    float floor;
    std::vector<int32_t> prompt;

    int32_t stride() const { return frames_per_token * hop; }
    int32_t frames() const { return capacity * frames_per_token; }
};

Config load_config(const BundleReader& reader) {
    const auto raw = reader.read_section("runtime.json");
    const auto json = nlohmann::json::parse(raw.begin(), raw.end());
    auto integer = [&](const char* key, int32_t low, int32_t high) {
        const auto& field = json.at(key);
        if (!field.is_number_integer() || field < low || field > high)
            throw std::invalid_argument(std::string("Voxtral Realtime invalid geometry: ") + key);
        return field.get<int32_t>();
    };
    Config config{integer("capacity", 1, 375),
                  integer("sample_rate", 16000, 16000),
                  integer("n_fft", 400, 400),
                  integer("hop_length", 160, 160),
                  integer("mels", 128, 128),
                  integer("frames_per_token", 8, 8),
                  integer("left_samples", 0, 480000),
                  integer("right_samples", 0, 480000),
                  integer("eos_token_id", 0, 131071),
                  integer("special_tokens", 1, 131072),
                  integer("width", 1, 8192),
                  integer("vocab_size", 1, 131072),
                  integer("decoder_layers", 1, 64),
                  integer("cache_width", 1, 8192),
                  json.at("log_mel_floor").get<float>(),
                  json.at("prompt_ids").get<std::vector<int32_t>>()};
    if (config.prompt.empty() ||
        config.prompt.size() >= static_cast<std::size_t>(config.capacity) ||
        config.left % config.stride() || config.right % config.stride() ||
        config.left + config.right >= config.capacity * config.stride() ||
        config.eos >= config.vocabulary_size || !std::isfinite(config.floor) ||
        std::any_of(config.prompt.begin(), config.prompt.end(),
                    [&](int32_t token) { return token < 0 || token >= config.vocabulary_size; }))
        throw std::invalid_argument("Voxtral Realtime invalid prompt or audio geometry");
    return config;
}

std::vector<float> load_filters(const BundleReader& reader, const Config& config) {
    const auto bytes = reader.read_section("mel_filters.f32");
    std::vector<float> filters(static_cast<std::size_t>(config.fft / 2 + 1) * config.mels);
    if (bytes.size() != filters.size() * sizeof(float))
        throw std::invalid_argument("Voxtral Realtime invalid mel filter size");
    std::memcpy(filters.data(), bytes.data(), bytes.size());
    return filters;
}

std::unique_ptr<ITrtModule> load_module(const FamilyContext& context, const char* name) {
    const auto bytes = context.reader.read_section(name);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Voxtral Realtime failed to load ") + name);
    module->set_timing_label(name);
    return module;
}

void check_cuda(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Voxtral Realtime cache update: ") +
                                 cudaGetErrorString(result));
}

class Pipeline final : public internal::IModel, public ISpeechTranscription {
  public:
    explicit Pipeline(const FamilyContext& context)
        : config_(load_config(context.reader)), filters_(load_filters(context.reader, config_)),
          vocabulary_(context.reader.read_section("vocabulary.bin"), config_.special),
          encoder_(load_module(context, "encoder.plan")),
          decoder_(load_module(context, "decoder.plan")) {
        if (vocabulary_.size() != config_.vocabulary_size)
            throw std::invalid_argument("Voxtral Realtime vocabulary and decoder disagree");
        validate_io();
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ISpeechTranscription>(*this, kFields)};
    }

    TextResult run(const internal::SpeechTranscriptionRequest& request,
                   internal::ConfigView options) override;

  private:
    void validate_io();
    std::vector<float> prepare_audio(const internal::SpeechTranscriptionRequest& request) const;
    int32_t predict(const char* audio_row, int32_t position, int32_t token,
                    const std::vector<std::uint16_t>& mask);

    Config config_;
    std::vector<float> filters_;
    Vocabulary vocabulary_;
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    std::vector<std::pair<char*, const void*>> cache_pairs_;
    std::mutex mutex_;
};

void Pipeline::validate_io() {
    auto require = [](ITrtModule& module, const std::string& name, DType dtype,
                      std::vector<int64_t> shape) {
        if ((!module.has_input(name) && !module.has_output(name)) ||
            module.tensor_shape(name) != shape || module.tensor_dtype(name) != dtype)
            throw std::invalid_argument("Voxtral Realtime tensor contract differs for " + name);
    };
    require(*encoder_, "input_features", DType::kFloat32, {config_.mels, config_.frames()});
    require(*encoder_, "audio_embeds", kBf16, {config_.capacity, config_.width});
    require(*decoder_, "audio_embed", kBf16, {1, config_.width});
    require(*decoder_, "attention_mask", kBf16, {config_.capacity});
    require(*decoder_, "token_id", DType::kInt32, {1});
    require(*decoder_, "position_id", DType::kInt32, {1});
    require(*decoder_, "logits", DType::kFloat32, {1, config_.vocabulary_size});
    for (int32_t layer = 0; layer < config_.layers; ++layer) {
        for (const char* kind : {"k", "v"}) {
            const auto suffix = std::string(kind) + "_" + std::to_string(layer);
            const auto cache = "cache_" + suffix;
            const auto present = "present_" + suffix;
            require(*decoder_, cache, kBf16, {config_.capacity, config_.cache_width});
            require(*decoder_, present, kBf16, {1, config_.cache_width});
            cache_pairs_.emplace_back(static_cast<char*>(decoder_->device_ptr(cache)),
                                      decoder_->device_ptr(present));
        }
    }
}

std::vector<float>
Pipeline::prepare_audio(const internal::SpeechTranscriptionRequest& request) const {
    const auto& audio = request.audio;
    if (audio.sample_rate.value_or(config_.sample_rate) !=
        static_cast<uint32_t>(config_.sample_rate))
        throw std::invalid_argument("Voxtral Realtime requires 16000 Hz PCM audio");
    if (request.source_language && *request.source_language != "auto")
        throw internal::ConfigError("Voxtral Realtime selects the language automatically");
    if (audio.channels == 0 || audio.samples.size() % audio.channels != 0)
        throw std::invalid_argument("Voxtral Realtime requires complete PCM frames");
    const auto stride = static_cast<std::size_t>(config_.stride());
    const auto padding = static_cast<std::size_t>(config_.left + config_.right);
    const auto available = static_cast<std::size_t>(config_.capacity) * stride - padding;
    const auto count = audio.samples.size() / audio.channels;
    if (count == 0 || count > available)
        throw std::invalid_argument("Voxtral Realtime recording falls outside the bundle capacity");
    const auto mono = downmix(audio.samples.data(), audio.samples.size(), audio.channels);
    const auto aligned = (count + stride - 1) / stride * stride;
    std::vector<float> padded(aligned + padding);
    std::copy(mono.begin(), mono.end(), padded.begin() + config_.left);
    return padded;
}

int32_t Pipeline::predict(const char* audio_row, int32_t position, int32_t token,
                          const std::vector<std::uint16_t>& mask) {
    TensorMap inputs{
        {"audio_embed", {const_cast<char*>(audio_row), {1, config_.width}, kBf16}},
        {"token_id", {&token, {1}, DType::kInt32}},
        {"position_id", {&position, {1}, DType::kInt32}},
        {"attention_mask", {const_cast<std::uint16_t*>(mask.data()), {config_.capacity}, kBf16}},
    };
    const auto output = decoder_->forward(inputs).at("logits");
    const auto* logits = static_cast<const float*>(output.data);
    if (!logits || !std::all_of(logits, logits + config_.vocabulary_size,
                                [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Voxtral Realtime produced invalid decoder logits");
    const auto bytes = static_cast<std::size_t>(config_.cache_width) * kBf16Bytes;
    for (const auto& [cache, present] : cache_pairs_)
        check_cuda(cudaMemcpyAsync(cache + position * bytes, present, bytes,
                                   cudaMemcpyDeviceToDevice, decoder_->stream()));
    return static_cast<int32_t>(std::max_element(logits, logits + config_.vocabulary_size) -
                                logits);
}

TextResult Pipeline::run(const internal::SpeechTranscriptionRequest& request,
                         internal::ConfigView options) {
    internal::validate_config(kFields, options);
    const auto start = Clock::now();
    const auto pcm = prepare_audio(request);
    const auto rows = static_cast<int32_t>(pcm.size() / config_.stride());
    const auto prompt_size = static_cast<int32_t>(config_.prompt.size());
    const auto requested = internal::config_get<int64_t>(options, kFields, "max_new_tokens");
    const auto budget = requested.value_or(rows - prompt_size);
    if (budget < 0 || budget > rows - prompt_size)
        throw internal::ConfigError(
            "Voxtral Realtime generation must fit the recording's audio rows");
    if (budget == 0)
        return {};
    auto features = log_mel_features(pcm, filters_, config_.fft, config_.hop, config_.mels,
                                     config_.floor, config_.frames());
    const auto setup_ms = milliseconds(start);
    const std::lock_guard lock(mutex_);
    const auto prefill_start = Clock::now();
    Tensor input{features.data(), {config_.mels, config_.frames()}, DType::kFloat32};
    const auto outputs = encoder_->forward({{"input_features", input}});
    const auto* embeds = static_cast<const char*>(outputs.at("audio_embeds").data);
    if (!embeds)
        throw std::runtime_error("Voxtral Realtime returned no audio embeddings");
    const auto row_bytes = static_cast<std::size_t>(config_.width) * kBf16Bytes;
    std::vector<std::uint16_t> mask(config_.capacity, kMaskedScore);
    const auto cache_bytes =
        static_cast<std::size_t>(config_.capacity) * config_.cache_width * kBf16Bytes;
    for (const auto& entry : cache_pairs_)
        check_cuda(cudaMemsetAsync(entry.first, 0, cache_bytes, decoder_->stream()));
    int32_t next = config_.prompt.front();
    for (int32_t position = 0; position < prompt_size; ++position) {
        mask[position] = 0;
        next = predict(embeds + position * row_bytes, position, config_.prompt[position], mask);
    }
    const double prefill_ms = milliseconds(prefill_start);
    const auto decode_start = Clock::now();
    std::vector<int32_t> generated;
    for (int32_t position = prompt_size;; ++position) {
        generated.push_back(next);
        if (next == config_.eos || generated.size() == static_cast<std::size_t>(budget))
            break;
        mask[position] = 0;
        next = predict(embeds + position * row_bytes, position, next, mask);
    }
    decoder_->sync();
    TextResult result{vocabulary_.decode(generated), std::move(generated), prefill_ms,
                      milliseconds(decode_start)};
    result.setup_ms = setup_ms;
    return result;
}

} // namespace
} // namespace trtmc::voxtral_realtime

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("voxtral_realtime does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument(
            "Voxtral Realtime requires the fixed speech_transcription task");
    return new trtmc::voxtral_realtime::Pipeline(context);
}
