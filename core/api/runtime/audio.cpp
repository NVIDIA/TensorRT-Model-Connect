/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "api_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace trtmc::api {

struct AudioFrameFeaturesStorage final : ResultStorage {
    explicit AudioFrameFeaturesStorage(internal::AudioFrameFeaturesResult result)
        : value(std::move(result)) {
        const auto features = matrix_result_view(value.features);
        if (value.sample_rate == 0 || value.frame_stride_samples == 0 ||
            !std::isfinite(value.first_frame_center_samples) ||
            value.first_frame_center_samples < 0)
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family returned an invalid audio frame timing grid"};
        for (const auto number : value.features.values)
            if (!std::isfinite(number))
                throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned nonfinite audio features"};
        view = {features, value.sample_rate, value.frame_stride_samples,
                value.first_frame_center_samples};
    }
    internal::AudioFrameFeaturesResult value;
    trtmc_audio_frame_features_view_v1 view{};
};
trtmc_status TRTMC_CALL audio_frame_features_view(const trtmc_result* result,
                                                  trtmc_audio_frame_features_view_v1* output,
                                                  trtmc_error** error) noexcept {
    if (output)
        *output = {};
    return guarded(error, [&] {
        require(output != nullptr, "audio frame feature view output is required");
        *output = require_result<AudioFrameFeaturesStorage>(result).view;
    });
}

internal::AudioView audio_view(const trtmc_audio_view_v1& input) {
    require(input.channels > 0, "audio channel count must be positive");
    require(input.has_sample_rate <= 1, "sample-rate presence must be zero or one");
    std::optional<std::uint32_t> sample_rate;
    if (input.has_sample_rate) {
        require(input.sample_rate > 0, "present audio sample rate must be positive");
        sample_rate = input.sample_rate;
    }
    const auto samples = checked_span(input.samples, input.sample_count);
    require(samples.size() % input.channels == 0, "interleaved audio has an incomplete frame");
    return {samples, sample_rate, input.channels};
}

AudioResultStorage::AudioResultStorage(internal::AudioResult value) : result(std::move(value)) {
    if (result.sample_rate == 0 || result.channels == 0 ||
        result.samples.size() % result.channels != 0)
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned invalid PCM audio metadata"};
}

void fill_audio_result_view(const AudioResultStorage& storage,
                            trtmc_audio_result_view_v1* output) noexcept {
    const auto& result = storage.result;
    *output = {
        {result.samples.data(), result.samples.size(), 1, result.sample_rate, result.channels},
        result.setup_ms,
        result.inference_ms};
}

trtmc_status TRTMC_CALL audio_result_view(const trtmc_result* result,
                                          trtmc_audio_result_view_v1* output,
                                          trtmc_error** error) noexcept {
    if (output)
        *output = {};
    return guarded(error, [&] {
        require(output != nullptr, "audio result view output is required");
        fill_audio_result_view(require_result<AudioResultStorage>(result), output);
    });
}

namespace {

extern "C" trtmc_status TRTMC_CALL audio_to_audio_run(trtmc_model* model,
                                                      const trtmc_audio_to_audio_request_v1* input,
                                                      const trtmc_config_view_v1* config,
                                                      trtmc_result** output,
                                                      trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio conversion request and result output are required");
        const internal::AudioToAudioRequest request{audio_view(input->audio)};
        require(request.audio.sample_rate.has_value(), "audio conversion input rate is required");
        const auto finite = [](float sample) { return std::isfinite(sample); };
        require(!request.audio.samples.empty() &&
                    std::all_of(request.audio.samples.begin(), request.audio.samples.end(), finite),
                "audio conversion requires nonempty finite PCM");
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task =
            require_interface<internal::IAudioToAudio>(model, internal::IAudioToAudio::kTask);
        validate_task_config(model_owner(model), internal::contract_key<internal::IAudioToAudio>(),
                             options.view());
        auto result = task.run(request, options.view());
        if (result.samples.empty() ||
            !std::all_of(result.samples.begin(), result.samples.end(), finite))
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "family returned empty or nonfinite PCM audio"};
        *output = make_result<AudioResultStorage>(std::move(result));
    });
}

trtmc_status TRTMC_CALL spectrogram_audio_run(trtmc_model* model,
                                              const trtmc_spectrogram_to_audio_request_v1* input,
                                              const trtmc_config_view_v1* config,
                                              trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "spectrogram request and output are required");
        const internal::SpectrogramToAudioRequest request{matrix_input(input->spectrogram)};
        const ConvertedConfig options(config);
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<internal::ISpectrogramToAudio>(
            model, internal::ISpectrogramToAudio::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::ISpectrogramToAudio>(),
                             options.view());
        *output = make_result<AudioResultStorage>(family.run(request, options.view()));
    });
}

internal::AudioCodebookTokensView
codebook_history(const trtmc_audio_codebook_tokens_view_v1& input) {
    const auto tokens = checked_span(input.tokens.data, input.tokens.size);
    require(input.frames == 0 || input.codebooks <= UINT64_MAX / input.frames,
            "audio history shape product overflows");
    require(input.tokens.size == input.codebooks * input.frames,
            "audio history token count differs from codebook/frame shape");
    return {tokens, input.codebooks, input.frames};
}
// The matrix and the original interleaved PCM must fit addressable host spans.
// Codec-specific token values, padding rules and identity matching belong to the family.
struct CodecPacketStorage final : ResultStorage {
    explicit CodecPacketStorage(internal::CodecTokenPacket packet) : value(std::move(packet)) {}
    internal::CodecTokenPacket value;
};
trtmc_status TRTMC_CALL codec_packet_view(const trtmc_result* result,
                                          trtmc_codec_token_packet_v1* out,
                                          trtmc_error** error) noexcept {
    if (out)
        *out = {};
    return guarded(error, [&] {
        require(out != nullptr, "codec packet output is required");
        const auto& p = require_result<CodecPacketStorage>(result).value;
        *out = {{{p.tokens.data(), p.tokens.size()}, p.codebooks, p.frames},
                p.audio_frames,
                p.sample_rate,
                p.channels,
                borrowed_string(p.codec_id)};
    });
}
trtmc_status TRTMC_CALL encode_codec_packet(trtmc_model* model,
                                            const trtmc_audio_to_codec_tokens_request_v1* input,
                                            const trtmc_config_view_v1* config, trtmc_result** out,
                                            trtmc_error** error) noexcept {
    if (out)
        *out = nullptr;
    return guarded(error, [&] {
        require(input && out &&
                    reinterpret_cast<std::uintptr_t>(input) %
                            alignof(trtmc_audio_to_codec_tokens_request_v1) ==
                        0,
                "aligned codec encoder request and output are required");
        const internal::AudioToCodecTokensRequest request{audio_view(input->audio)};
        const auto& audio = request.audio;
        require(!audio.samples.empty() &&
                    reinterpret_cast<std::uintptr_t>(audio.samples.data()) % alignof(float) == 0,
                "codec input requires nonempty aligned PCM");
        const ConvertedConfig options(config);
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<internal::IAudioToCodecTokens>(
            model, internal::IAudioToCodecTokens::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::IAudioToCodecTokens>(),
                             options.view());
        auto p = family.run(request, options.view());
        if (p.codebooks == 0 || p.frames == 0 || p.codebooks > UINT64_MAX / p.frames ||
            p.tokens.size() != p.codebooks * p.frames || p.codec_id.empty() || p.sample_rate == 0 ||
            (audio.sample_rate && p.sample_rate != *audio.sample_rate) ||
            p.channels != audio.channels || p.audio_frames != audio.samples.size() / audio.channels)
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family returned inconsistent codec packet metadata"};
        *out = make_result<CodecPacketStorage>(std::move(p));
    });
}
trtmc_status TRTMC_CALL decode_codec_packet(trtmc_model* model,
                                            const trtmc_codec_tokens_to_audio_request_v1* input,
                                            const trtmc_config_view_v1* config, trtmc_result** out,
                                            trtmc_error** error) noexcept {
    if (out)
        *out = nullptr;
    return guarded(error, [&] {
        require(input && out &&
                    reinterpret_cast<std::uintptr_t>(input) %
                            alignof(trtmc_codec_tokens_to_audio_request_v1) ==
                        0,
                "aligned codec decoder request and output are required");
        const auto& p = input->packet;
        const auto codes = codebook_history(p.codes);
        const auto id = string_view(p.codec_id);
        require(!id.empty() && p.sample_rate > 0 && p.channels > 0 && p.audio_frames > 0 &&
                    p.audio_frames <= UINT64_MAX / p.channels && codes.codebooks && codes.frames &&
                    reinterpret_cast<std::uintptr_t>(codes.tokens.data()) % alignof(std::int32_t) ==
                        0,
                "codec packet requires valid identity, dimensions, aligned IDs and PCM format");
        const auto sample_count = checked_size(p.audio_frames * p.channels, sizeof(float));
        const internal::CodecTokensToAudioRequest request{
            {codes, p.audio_frames, p.sample_rate, p.channels, id}};
        const ConvertedConfig options(config);
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<internal::ICodecTokensToAudio>(
            model, internal::ICodecTokensToAudio::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::ICodecTokensToAudio>(),
                             options.view());
        auto audio = family.run(request, options.view());
        if (audio.channels != p.channels || audio.sample_rate != p.sample_rate ||
            audio.samples.size() != sample_count)
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family returned PCM inconsistent with the codec packet"};
        *out = make_result<AudioResultStorage>(std::move(audio));
    });
}

internal::SemanticAcousticHistoryView
token_history(const trtmc_semantic_acoustic_history_view_v1& input) {
    return {checked_span(input.semantic_tokens.data, input.semantic_tokens.size),
            codebook_history(input.coarse_tokens), codebook_history(input.fine_tokens)};
}
trtmc_status TRTMC_CALL codec_audio_run(
    trtmc_model* model, const trtmc_audio_codebook_tokens_to_audio_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "codec token request and output are required");
        require(input->codes.codebooks > 0 && input->codes.frames > 0,
                "codec token dimensions must be positive");
        const internal::AudioCodebookTokensToAudioRequest request{codebook_history(input->codes)};
        const ConvertedConfig options(config);
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<internal::IAudioCodebookTokensToAudio>(
            model, internal::IAudioCodebookTokensToAudio::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::IAudioCodebookTokensToAudio>(),
                             options.view());
        *output = make_result<AudioResultStorage>(family.run(request, options.view()));
    });
}

trtmc_status TRTMC_CALL history_audio_run(
    trtmc_model* model, const trtmc_text_audio_token_history_to_audio_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio history request and output are required");
        const internal::TextAudioTokenHistoryToAudioRequest request{string_view(input->prompt),
                                                                    token_history(input->history)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<internal::ITextAudioTokenHistoryToAudio>(
            model, internal::ITextAudioTokenHistoryToAudio::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::ITextAudioTokenHistoryToAudio>(),
                             options.view());
        *output = make_result<AudioResultStorage>(family.run(request, options.view()));
    });
}

std::optional<std::string_view> language(std::uint32_t present, trtmc_string_view value) {
    require(present <= 1, "language presence must be zero or one");
    if (!present)
        return std::nullopt;
    const auto text = string_view(value);
    require(!text.empty(), "present language must not be empty");
    return text;
}

internal::SpeechTranscriptionRequest
transcription_request(const trtmc_speech_transcription_request_v1& input) {
    return {audio_view(input.audio), language(input.has_source_language, input.source_language)};
}

internal::SpeechTranslationRequest
translation_request(const trtmc_speech_translation_request_v1& input) {
    return {audio_view(input.audio), language(input.has_target_language, input.target_language),
            language(input.has_source_language, input.source_language)};
}

extern "C" trtmc_status TRTMC_CALL text_to_audio_run(trtmc_model* model,
                                                     const trtmc_text_to_audio_request_v1* input,
                                                     const trtmc_config_view_v1* config,
                                                     trtmc_result** output,
                                                     trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio request and result output are required");
        const internal::TextToAudioRequest request{string_view(input->prompt)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task =
            require_interface<internal::ITextToAudio>(model, internal::ITextToAudio::kTask);
        validate_task_config(model_owner(model), internal::contract_key<internal::ITextToAudio>(),
                             options.view());
        *output = make_result<AudioResultStorage>(task.run(request, options.view()));
    });
}

extern "C" trtmc_status TRTMC_CALL text_to_speech_run(trtmc_model* model,
                                                      const trtmc_text_to_speech_request_v1* input,
                                                      const trtmc_config_view_v1* config,
                                                      trtmc_result** output,
                                                      trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "speech request and result output are required");
        const internal::TextToSpeechRequest request{string_view(input->text),
                                                    language(input->has_language, input->language)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task =
            require_interface<internal::ITextToSpeech>(model, internal::ITextToSpeech::kTask);
        validate_task_config(model_owner(model), internal::contract_key<internal::ITextToSpeech>(),
                             options.view());
        *output = make_result<AudioResultStorage>(task.run(request, options.view()));
    });
}

extern "C" trtmc_status TRTMC_CALL speech_transcription_run(
    trtmc_model* model, const trtmc_speech_transcription_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "transcription request and result output are required");
        const auto request = transcription_request(*input);
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::ISpeechTranscription>(
            model, internal::ISpeechTranscription::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::ISpeechTranscription>(),
                             options.view());
        *output = make_result<TextResultStorage>(task.run(request, options.view()));
    });
}

extern "C" trtmc_status TRTMC_CALL speech_translation_run(
    trtmc_model* model, const trtmc_speech_translation_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "speech translation request and result output are required");
        const auto request = translation_request(*input);
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::ISpeechTranslation>(
            model, internal::ISpeechTranslation::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::ISpeechTranslation>(),
                             options.view());
        *output = make_result<TextResultStorage>(task.run(request, options.view()));
    });
}

extern "C" trtmc_status TRTMC_CALL language_identification_run(
    trtmc_model* model, const trtmc_audio_language_identification_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "language identification request and result output are required");
        const internal::AudioLanguageIdentificationRequest request{audio_view(input->audio)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IAudioLanguageIdentification>(
            model, internal::IAudioLanguageIdentification::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::IAudioLanguageIdentification>(),
                             options.view());
        auto result = task.run(request, options.view());
        if (result.labels.size() != result.scores.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "language identification needs one language label per score"};
        for (const auto& label : result.labels)
            if (label.empty())
                throw ApiFailure{TRTMC_INTERNAL_ERROR,
                                 "language identification returned an empty language label"};
        *output = make_result<LabelScoresStorage>(std::move(result));
    });
}

extern "C" trtmc_status TRTMC_CALL audio_to_class_scores_run(
    trtmc_model* model, const trtmc_audio_to_class_scores_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio class-scores request and result output are required");
        const internal::AudioToClassScoresRequest request{audio_view(input->audio)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IAudioToClassScores>(
            model, internal::IAudioToClassScores::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::IAudioToClassScores>(),
                             options.view());
        auto result = task.run(request, options.view());
        if (result.scores.empty())
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "audio class scores are empty"};
        if (!result.labels.empty() && result.labels.size() != result.scores.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "audio class scores need one label per score when labelled"};
        if (result.vocabulary_id.empty())
            for (const auto& label : result.labels)
                if (label.empty())
                    throw ApiFailure{TRTMC_INTERNAL_ERROR,
                                     "audio class scores without a vocabulary need named labels"};
        *output = make_result<LabelScoresStorage>(std::move(result));
    });
}

void require_named_labels(const std::vector<std::string>& labels) {
    if (labels.empty() || labels.size() > UINT32_MAX)
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed labels need between one and 2^32-1 labels"};
    for (const auto& label : labels)
        if (label.empty())
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed labels must name every label"};
}

void require_valid_interval(const internal::TimedLabel& interval, std::size_t label_count) {
    if (!std::isfinite(interval.start_seconds) || !std::isfinite(interval.end_seconds) ||
        interval.start_seconds < 0 || interval.end_seconds <= interval.start_seconds)
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed label interval is empty or not finite"};
    if (interval.label >= label_count)
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed label interval names an unknown label"};
}

bool ordered_after(const internal::TimedLabel& interval, const internal::TimedLabel& previous) {
    return interval.start_seconds > previous.start_seconds ||
           (interval.start_seconds == previous.start_seconds && interval.label > previous.label);
}

void require_ordered_intervals(const std::vector<internal::TimedLabel>& intervals,
                               std::size_t label_count) {
    std::vector<double> label_end(label_count, 0.0);
    for (std::size_t index = 0; index < intervals.size(); ++index) {
        const auto& interval = intervals[index];
        require_valid_interval(interval, label_count);
        if (index > 0 && !ordered_after(interval, intervals[index - 1]))
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "timed label intervals are not ordered by start, then label"};
        if (interval.start_seconds < label_end[interval.label])
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "intervals of one timed label overlap"};
        label_end[interval.label] = interval.end_seconds;
    }
}

void require_frame_score_values(const std::vector<float>& scores, bool probability) {
    for (const float score : scores) {
        if (!std::isfinite(score))
            throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed label frame scores must be finite"};
        if (probability && (score < 0.0F || score > 1.0F))
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "timed label probability frame scores must lie in [0, 1]"};
    }
}

void require_frame_scores(const internal::TimedLabelsResult& result) {
    if (result.frame_scores.empty()) {
        if (result.frame_count != 0 || result.frame_seconds != 0)
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "timed labels without frame scores declare frames"};
        return;
    }
    const auto labels = static_cast<std::uint64_t>(result.labels.size());
    if (result.frame_count == 0 || result.frame_count > UINT64_MAX / labels ||
        result.frame_count * labels != result.frame_scores.size())
        throw ApiFailure{TRTMC_INTERNAL_ERROR,
                         "timed label frame scores are not one row per frame and label"};
    if (!std::isfinite(result.frame_seconds) || result.frame_seconds <= 0)
        throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed label frames need a positive duration"};
    switch (result.score_kind) {
    case internal::ScoreKind::Logit:
    case internal::ScoreKind::Unbounded:
        require_frame_score_values(result.frame_scores, false);
        return;
    case internal::ScoreKind::Probability:
        require_frame_score_values(result.frame_scores, true);
        return;
    }
    throw ApiFailure{TRTMC_INTERNAL_ERROR, "timed label frame scores have an unknown kind"};
}

struct TimedLabelsStorage final : ResultStorage {
    explicit TimedLabelsStorage(internal::TimedLabelsResult value) : result(std::move(value)) {
        require_named_labels(result.labels);
        require_ordered_intervals(result.intervals, result.labels.size());
        require_frame_scores(result);
        intervals.reserve(result.intervals.size());
        for (const auto& interval : result.intervals)
            intervals.push_back({interval.start_seconds, interval.end_seconds, interval.label});
        labels.reserve(result.labels.size());
        for (const auto& label : result.labels)
            labels.push_back(borrowed_string(label));
    }
    internal::TimedLabelsResult result;
    std::vector<trtmc_timed_label_v1> intervals;
    std::vector<trtmc_string_view> labels;
};

extern "C" trtmc_status TRTMC_CALL audio_to_timed_labels_run(
    trtmc_model* model, const trtmc_audio_to_timed_labels_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio timed-labels request and result output are required");
        const internal::AudioToTimedLabelsRequest request{audio_view(input->audio)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IAudioToTimedLabels>(
            model, internal::IAudioToTimedLabels::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::IAudioToTimedLabels>(),
                             options.view());
        *output = make_result<TimedLabelsStorage>(task.run(request, options.view()));
    });
}

trtmc_status TRTMC_CALL timed_labels_result_view(const trtmc_result* result,
                                                 trtmc_timed_labels_view_v1* output,
                                                 trtmc_error** error) noexcept {
    if (output)
        *output = {};
    return guarded(error, [&] {
        require(output != nullptr, "timed labels output is required");
        const auto& storage = require_result<TimedLabelsStorage>(result);
        const auto& value = storage.result;
        const bool framed = !value.frame_scores.empty();
        *output = {storage.intervals.data(),
                   storage.intervals.size(),
                   {storage.labels.data(), storage.labels.size()},
                   borrowed_string(value.vocabulary_id),
                   {value.frame_scores.data(), value.frame_scores.size(), value.frame_count,
                    framed ? value.labels.size() : 0},
                   value.frame_seconds,
                   framed ? static_cast<std::uint32_t>(value.score_kind) : 0U,
                   value.setup_ms,
                   value.inference_ms};
    });
}

extern "C" trtmc_status TRTMC_CALL audio_to_frame_features_run(
    trtmc_model* model, const trtmc_audio_to_frame_features_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio frame-feature request and result output are required");
        const internal::AudioToFrameFeaturesRequest request{audio_view(input->audio)};
        const ConvertedConfig options(config);
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IAudioToFrameFeatures>(
            model, internal::IAudioToFrameFeatures::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::IAudioToFrameFeatures>(),
                             options.view());
        *output = make_result<AudioFrameFeaturesStorage>(task.run(request, options.view()));
    });
}

extern "C" trtmc_status TRTMC_CALL speech_response_run(
    trtmc_model* model, const trtmc_speech_to_speech_response_request_v1* input,
    const trtmc_config_view_v1* config, trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "speech response request and result output are required");
        const internal::SpeechToSpeechResponseRequest request{audio_view(input->audio)};
        const ConvertedConfig options(config);

        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::ISpeechToSpeechResponse>(
            model, internal::ISpeechToSpeechResponse::kTask);
        validate_task_config(model_owner(model),
                             internal::contract_key<internal::ISpeechToSpeechResponse>(),
                             options.view());
        *output = make_result<AudioResultStorage>(task.run(request, options.view()));
    });
}

extern "C" trtmc_status TRTMC_CALL batch_transcription_run(
    trtmc_model* model, const trtmc_batch_speech_transcription_request_v1* input,
    trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "transcription batch and result output are required");
        const auto source = checked_span(input->items, input->count);
        std::vector<ConvertedConfig> configs;
        std::vector<internal::BatchSpeechTranscriptionItem> items;
        configs.reserve(source.size());
        items.reserve(source.size());
        for (const auto& item : source) {
            configs.emplace_back(&item.config);

            items.push_back({transcription_request(item.input), configs.back().view()});
        }
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IBatchSpeechTranscription>(
            model, internal::IBatchSpeechTranscription::kTask);
        validate_batch_configs(model_owner(model),
                               internal::contract_key<internal::IBatchSpeechTranscription>(),
                               configs);
        auto result = task.run_batch({{items.data(), items.size()}});
        if (result.size() != items.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family ASR batch result count differs from input count"};
        *output = make_result<BatchTextResultStorage>(std::move(result));
    });
}

extern "C" trtmc_status TRTMC_CALL
batch_translation_run(trtmc_model* model, const trtmc_batch_speech_translation_request_v1* input,
                      trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "translation batch and result output are required");
        const auto source = checked_span(input->items, input->count);
        std::vector<ConvertedConfig> configs;
        std::vector<internal::BatchSpeechTranslationItem> items;
        configs.reserve(source.size());
        items.reserve(source.size());
        for (const auto& item : source) {
            configs.emplace_back(&item.config);

            items.push_back({translation_request(item.input), configs.back().view()});
        }
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IBatchSpeechTranslation>(
            model, internal::IBatchSpeechTranslation::kTask);
        validate_batch_configs(model_owner(model),
                               internal::contract_key<internal::IBatchSpeechTranslation>(),
                               configs);
        auto result = task.run_batch({{items.data(), items.size()}});
        if (result.size() != items.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family translation batch result count differs from input count"};
        *output = make_result<BatchTextResultStorage>(std::move(result));
    });
}

extern "C" trtmc_status TRTMC_CALL
mixed_batch_run(trtmc_model* model, const trtmc_mixed_batch_speech_to_text_request_v1* input,
                trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "mixed speech batch and result output are required");
        const auto source = checked_span(input->items, input->count);
        std::vector<ConvertedConfig> configs;
        std::vector<internal::MixedBatchSpeechToTextItem> items;
        configs.reserve(source.size());
        items.reserve(source.size());
        for (const auto& item : source) {
            configs.emplace_back(&item.config);

            switch (item.kind) {
            case TRTMC_SPEECH_TEXT_TRANSCRIPTION:
                items.push_back(
                    {transcription_request(item.input.transcription), configs.back().view()});
                break;
            case TRTMC_SPEECH_TEXT_TRANSLATION:
                items.push_back(
                    {translation_request(item.input.translation), configs.back().view()});
                break;
            default:
                throw ApiFailure{TRTMC_INVALID_ARGUMENT, "unknown mixed speech item kind"};
            }
        }
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IMixedBatchSpeechToText>(
            model, internal::IMixedBatchSpeechToText::kTask);
        validate_batch_configs(model_owner(model),
                               internal::contract_key<internal::IMixedBatchSpeechToText>(),
                               configs);
        auto result = task.run_batch({{items.data(), items.size()}});
        if (result.size() != items.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family mixed speech batch count differs from input count"};
        *output = make_result<BatchTextResultStorage>(std::move(result));
    });
}

struct BatchAudioStorage final : ResultStorage {
    explicit BatchAudioStorage(internal::BatchAudioResult results) {
        items.reserve(results.size());
        for (auto& result : results)
            items.push_back(std::make_unique<AudioResultStorage>(std::move(result)));
    }
    std::vector<std::unique_ptr<AudioResultStorage>> items;
};

trtmc_status TRTMC_CALL audio_batch_count(const trtmc_result* result, std::uint64_t* output,
                                          trtmc_error** error) noexcept {
    if (output)
        *output = 0;
    return guarded(error, [&] {
        require(output != nullptr, "audio batch count output is required");
        *output = require_result<BatchAudioStorage>(result).items.size();
    });
}

trtmc_status TRTMC_CALL audio_batch_item(const trtmc_result* result, std::uint64_t index,
                                         trtmc_audio_result_view_v1* output,
                                         trtmc_error** error) noexcept {
    if (output)
        *output = {};
    return guarded(error, [&] {
        require(output != nullptr, "audio item view output is required");
        const auto& batch = require_result<BatchAudioStorage>(result);
        require(index < batch.items.size(), "audio item index is out of range");
        fill_audio_result_view(*batch.items[static_cast<std::size_t>(index)], output);
    });
}

trtmc_status TRTMC_CALL history_audio_batch_run(
    trtmc_model* model, const trtmc_batch_text_audio_token_history_to_audio_request_v1* input,
    trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio history batch request and output are required");
        const auto history = token_history(input->history);
        const auto source = checked_span(input->items, input->count);
        require(!source.empty(), "audio history batch requires at least one item");
        std::vector<ConvertedConfig> configs;
        std::vector<internal::BatchTextToAudioItem> items;
        configs.reserve(source.size());
        items.reserve(source.size());
        for (size_t index = 0; index < source.size(); ++index) {
            try {
                configs.emplace_back(&source[index].config);

                items.push_back({{string_view(source[index].input.prompt)}, configs.back().view()});
            } catch (const internal::ConfigError& failure) {
                throw OwnedApiFailure{TRTMC_INVALID_CONFIG, "batch item[" + std::to_string(index) +
                                                                "]: " + failure.what()};
            } catch (const ApiFailure& failure) {
                throw OwnedApiFailure{failure.status, "batch item[" + std::to_string(index) +
                                                          "]: " + failure.message};
            }
        }
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& family = require_interface<internal::IBatchTextAudioTokenHistoryToAudio>(
            model, internal::IBatchTextAudioTokenHistoryToAudio::kTask);
        validate_batch_configs(
            model_owner(model),
            internal::contract_key<internal::IBatchTextAudioTokenHistoryToAudio>(), configs);
        auto results = family.run_batch({history, {items.data(), items.size()}});
        if (results.size() != items.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "history audio batch result count differs from input count"};
        *output = make_result<BatchAudioStorage>(std::move(results));
    });
}

trtmc_status TRTMC_CALL text_audio_batch_run(trtmc_model* model,
                                             const trtmc_batch_text_to_audio_request_v1* input,
                                             trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "audio batch request and result output are required");
        const auto source = checked_span(input->items, input->count);
        require(!source.empty(), "audio generation batch must contain at least one item");
        std::vector<ConvertedConfig> configs;
        std::vector<internal::BatchTextToAudioItem> items;
        configs.reserve(source.size());
        items.reserve(source.size());
        for (const auto& item : source) {
            configs.emplace_back(&item.config);

            items.push_back({{string_view(item.input.prompt)}, configs.back().view()});
        }
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IBatchTextToAudio>(
            model, internal::IBatchTextToAudio::kTask);
        validate_batch_configs(model_owner(model),
                               internal::contract_key<internal::IBatchTextToAudio>(), configs);
        auto result = task.run_batch({{items.data(), items.size()}});
        if (result.size() != items.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family audio batch count differs from input count"};
        *output = make_result<BatchAudioStorage>(std::move(result));
    });
}

trtmc_status TRTMC_CALL text_speech_batch_run(trtmc_model* model,
                                              const trtmc_batch_text_to_speech_request_v1* input,
                                              trtmc_result** output, trtmc_error** error) noexcept {
    if (output)
        *output = nullptr;
    return guarded(error, [&] {
        require(input && output, "speech batch request and result output are required");
        const auto source = checked_span(input->items, input->count);
        require(!source.empty(), "speech generation batch must contain at least one item");
        std::vector<ConvertedConfig> configs;
        std::vector<internal::BatchTextToSpeechItem> items;
        configs.reserve(source.size());
        items.reserve(source.size());
        for (const auto& item : source) {
            configs.emplace_back(&item.config);

            items.push_back({{string_view(item.input.text),
                              language(item.input.has_language, item.input.language)},
                             configs.back().view()});
        }
        std::lock_guard<std::mutex> lock(model_mutex(model));
        auto& task = require_interface<internal::IBatchTextToSpeech>(
            model, internal::IBatchTextToSpeech::kTask);
        validate_batch_configs(model_owner(model),
                               internal::contract_key<internal::IBatchTextToSpeech>(), configs);
        auto result = task.run_batch({{items.data(), items.size()}});
        if (result.size() != items.size())
            throw ApiFailure{TRTMC_INTERNAL_ERROR,
                             "family speech batch count differs from input count"};
        *output = make_result<BatchAudioStorage>(std::move(result));
    });
}

const trtmc_audio_to_audio_api_v1 audio_conversion_api{
    {1, 0, sizeof(audio_conversion_api)}, audio_to_audio_run, audio_result_view};
static_assert(offsetof(trtmc_audio_to_audio_api_v1, header) == 0);
const trtmc_text_to_audio_api_v1 text_audio_api{
    {1, 0, sizeof(text_audio_api)}, text_to_audio_run, audio_result_view};
const trtmc_spectrogram_to_audio_api_v1 spectrogram_audio_api{
    {1, 0, sizeof(spectrogram_audio_api)}, spectrogram_audio_run, audio_result_view};
static_assert(offsetof(trtmc_spectrogram_to_audio_api_v1, header) == 0);
const trtmc_text_audio_token_history_to_audio_api_v1 history_audio_api{
    {1, 0, sizeof(history_audio_api)}, history_audio_run, audio_result_view};
static_assert(offsetof(trtmc_text_audio_token_history_to_audio_api_v1, header) == 0);
const trtmc_text_to_speech_api_v1 text_speech_api{
    {1, 0, sizeof(text_speech_api)}, text_to_speech_run, audio_result_view};
const trtmc_speech_transcription_api_v1 transcription_api{
    {1, 0, sizeof(transcription_api)}, speech_transcription_run, text_result_view};
const trtmc_speech_translation_api_v1 translation_api{
    {1, 0, sizeof(translation_api)}, speech_translation_run, text_result_view};
const trtmc_audio_language_identification_api_v1 language_api{
    {1, 0, sizeof(language_api)}, language_identification_run, label_scores_result_view};
const trtmc_audio_to_class_scores_api_v1 audio_class_scores_api{
    {1, 0, sizeof(audio_class_scores_api)}, audio_to_class_scores_run, label_scores_result_view};
const trtmc_audio_to_timed_labels_api_v1 audio_timed_labels_api{
    {1, 0, sizeof(audio_timed_labels_api)}, audio_to_timed_labels_run, timed_labels_result_view};
const trtmc_audio_to_frame_features_api_v1 audio_frame_features_api{
    {1, 0, sizeof(audio_frame_features_api)},
    audio_to_frame_features_run,
    audio_frame_features_view};
static_assert(offsetof(trtmc_audio_to_frame_features_api_v1, header) == 0);
const trtmc_speech_to_speech_response_api_v1 response_api{
    {1, 0, sizeof(response_api)}, speech_response_run, audio_result_view};
const trtmc_audio_to_codec_tokens_api_v1 encode_packet_api{
    {1, 0, sizeof(encode_packet_api)}, encode_codec_packet, codec_packet_view};
const trtmc_codec_tokens_to_audio_api_v1 decode_packet_api{
    {1, 0, sizeof(decode_packet_api)}, decode_codec_packet, audio_result_view};
const trtmc_audio_codebook_tokens_to_audio_api_v1 codec_audio_api{
    {1, 0, sizeof(codec_audio_api)}, codec_audio_run, audio_result_view};
const trtmc_batch_speech_transcription_api_v1 batch_transcription_api{
    {1, 0, sizeof(batch_transcription_api)},
    batch_transcription_run,
    text_batch_result_count,
    text_batch_result_item_view};
const trtmc_batch_speech_translation_api_v1 batch_translation_api{
    {1, 0, sizeof(batch_translation_api)},
    batch_translation_run,
    text_batch_result_count,
    text_batch_result_item_view};
const trtmc_mixed_batch_speech_to_text_api_v1 mixed_batch_api{{1, 0, sizeof(mixed_batch_api)},
                                                              mixed_batch_run,
                                                              text_batch_result_count,
                                                              text_batch_result_item_view};
const trtmc_batch_text_to_audio_api_v1 batch_text_audio_api{{1, 0, sizeof(batch_text_audio_api)},
                                                            text_audio_batch_run,
                                                            audio_batch_count,
                                                            audio_batch_item};
const trtmc_batch_text_to_speech_api_v1 batch_text_speech_api{{1, 0, sizeof(batch_text_speech_api)},
                                                              text_speech_batch_run,
                                                              audio_batch_count,
                                                              audio_batch_item};

const trtmc_batch_text_audio_token_history_to_audio_api_v1 history_audio_batch_api{
    {1, 0, sizeof(history_audio_batch_api)},
    history_audio_batch_run,
    audio_batch_count,
    audio_batch_item};
static_assert(offsetof(trtmc_batch_text_audio_token_history_to_audio_api_v1, header) == 0);

const TaskBinding bindings[] = {
    {internal::IAudioToAudio::kTask, 1, 0, &audio_conversion_api.header},
    {internal::ISpectrogramToAudio::kTask, 1, 0, &spectrogram_audio_api.header},
    {internal::IBatchTextAudioTokenHistoryToAudio::kTask, 1, 0, &history_audio_batch_api.header},
    {internal::ITextAudioTokenHistoryToAudio::kTask, 1, 0, &history_audio_api.header},
    {internal::ITextToAudio::kTask, 1, 0, &text_audio_api.header},
    {internal::ITextToSpeech::kTask, 1, 0, &text_speech_api.header},
    {internal::IAudioToCodecTokens::kTask, 1, 0, &encode_packet_api.header},
    {internal::ICodecTokensToAudio::kTask, 1, 0, &decode_packet_api.header},
    {internal::IAudioCodebookTokensToAudio::kTask, 1, 0, &codec_audio_api.header},
    {internal::ISpeechTranscription::kTask, 1, 0, &transcription_api.header},
    {internal::ISpeechTranslation::kTask, 1, 0, &translation_api.header},
    {internal::IAudioLanguageIdentification::kTask, 1, 0, &language_api.header},
    {internal::IAudioToClassScores::kTask, 1, 0, &audio_class_scores_api.header},
    {internal::IAudioToTimedLabels::kTask, 1, 0, &audio_timed_labels_api.header},
    {internal::IAudioToFrameFeatures::kTask, 1, 0, &audio_frame_features_api.header},
    {internal::ISpeechToSpeechResponse::kTask, 1, 0, &response_api.header},
    {internal::IBatchSpeechTranscription::kTask, 1, 0, &batch_transcription_api.header},
    {internal::IBatchSpeechTranslation::kTask, 1, 0, &batch_translation_api.header},
    {internal::IMixedBatchSpeechToText::kTask, 1, 0, &mixed_batch_api.header},
    {internal::IBatchTextToAudio::kTask, 1, 0, &batch_text_audio_api.header},
    {internal::IBatchTextToSpeech::kTask, 1, 0, &batch_text_speech_api.header},
};

} // namespace

Span<const TaskBinding> audio_task_bindings() noexcept {
    return bindings;
}

} // namespace trtmc::api
