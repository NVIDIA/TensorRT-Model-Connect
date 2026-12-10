/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/magpie_tts/runtime/speech_tasks.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>

namespace trtmc {
namespace {
using internal::ConfigField;
using internal::ConfigKind;
const ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, int64_t{128},
     "Codec frame budget. Nonpositive values select 512, limited by the built decoder cache."},
    {"seed", ConfigKind::I64, int64_t{-1},
     "Signed native sampling seed. A negative value uses the bundle default."},
    {"talker_max_new_tokens", ConfigKind::I64, int64_t{0},
     "This single-stage speech decoder accepts zero."},
    {"chunk_frames", ConfigKind::I64, int64_t{32},
     "Number of codec frames between streaming deliveries."},
};
const Span<const ConfigField> synthesis_fields{fields, 3};
int32_t integer(internal::ConfigView config, Span<const ConfigField> schema,
                std::string_view name) {
    auto value = *internal::config_get<int64_t>(config, schema, name);
    if (value < INT32_MIN || value > INT32_MAX)
        throw internal::ConfigError(std::string(name) + " must fit a signed 32-bit integer");
    return static_cast<int32_t>(value);
}
AudioGenerationConfig controls(internal::ConfigView options, Span<const ConfigField> schema) {
    internal::validate_config(schema, options);
    AudioGenerationConfig cfg;
    const auto budget = integer(options, schema, "max_new_tokens");
    cfg.max_new_tokens = budget > 0 ? budget : 512;
    cfg.seed = integer(options, schema, "seed");
    if (integer(options, schema, "talker_max_new_tokens") != 0)
        throw internal::ConfigError("Magpie TTS has no separate talker stage");
    return cfg;
}
std::string transcript(const internal::TextToSpeechRequest& req) {
    if (req.language && *req.language != "en")
        throw std::invalid_argument("Magpie TTS uses the bundle's English IPA tokenizer");
    if ((!req.text.empty() && !req.text.data()) || req.text.size() > INT32_MAX)
        throw std::invalid_argument("invalid Magpie transcript storage");
    return std::string(req.text);
}
struct StopDelivery {};
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace

std::vector<internal::TaskInstance> MagpieSpeechTasks::bindings() {
    return {internal::bind<internal::ITextToSpeech>(*this, synthesis_fields),
            internal::bind<internal::IStreamingTextToSpeech>(*this, fields)};
}

internal::AudioResult MagpieSpeechTasks::run(const internal::TextToSpeechRequest& req,
                                             internal::ConfigView options) {
    const auto cfg = controls(options, synthesis_fields);
    const auto text = transcript(req);
    const auto start = Clock::now();
    auto audio = audio_.generate_audio(text, cfg);
    if (audio.sample_rate <= 0 || static_cast<uint32_t>(audio.sample_rate) != rate_ ||
        audio.num_channels != 1 || audio.num_samples < 0 ||
        static_cast<size_t>(audio.num_samples) != audio.samples.size())
        throw std::runtime_error("Magpie TTS returned inconsistent mono PCM");
    return {std::move(audio.samples), rate_, 1, 0, elapsed(start)};
}

internal::StreamingAudioSummary MagpieSpeechTasks::run(const internal::TextToSpeechRequest& req,
                                                       internal::ConfigView options,
                                                       const internal::AudioChunkSink& sink) {
    const auto cfg = controls(options, fields);
    const auto chunk_frames = integer(options, fields, "chunk_frames");
    if (chunk_frames <= 0)
        throw internal::ConfigError("Magpie chunk_frames must be positive");
    if (!sink)
        throw std::invalid_argument("Magpie streaming requires a callback");
    const auto text = transcript(req);
    const auto start = Clock::now();
    bool stopped = false;
    std::exception_ptr callback_error;
    uint64_t delivered = 0;
    try {
        const auto produced = stream_.generate_audio_streaming(
            text, cfg,
            [&](const float* samples, int32_t count, int32_t rate) {
                if (stopped || callback_error)
                    return;
                if (!samples || count <= 0 || rate <= 0 || static_cast<uint32_t>(rate) != rate_)
                    throw std::runtime_error("Magpie streaming returned inconsistent mono PCM");
                delivered += static_cast<uint32_t>(count);
                try {
                    stopped = !sink({{samples, static_cast<std::size_t>(count)}, rate_, 1});
                } catch (...) {
                    if (!distributed_)
                        throw;
                    callback_error = std::current_exception();
                }
                // A rank may decline more audio without abandoning its peers' decoder collectives.
                if (stopped && !distributed_)
                    throw StopDelivery{};
            },
            chunk_frames);
        if (!stopped && !callback_error &&
            (produced < 0 || static_cast<uint64_t>(produced) != delivered))
            throw std::runtime_error("Magpie streaming sample count does not match delivery");
    } catch (const StopDelivery&) {
    }
    if (callback_error)
        std::rethrow_exception(callback_error);
    return {delivered,
            delivered,
            {rate_, 1},
            stopped ? internal::AudioDeliveryOutcome::Stopped
                    : internal::AudioDeliveryOutcome::Complete,
            0,
            elapsed(start)};
}
} // namespace trtmc
