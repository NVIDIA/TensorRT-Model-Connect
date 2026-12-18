/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace {
using namespace trtmc::internal;

struct Options {
    double gain{0};
    std::int64_t speaker{0};
    bool normalize{false};
    std::string preset;
    std::string suffix;
    std::int64_t max_output_tokens{224};
};

TextResult transcript(std::string text, const AudioView& audio, std::vector<std::int32_t> ids) {
    TextResult result;
    result.text = std::move(text);
    result.token_ids = std::move(ids);
    result.setup_ms = audio.channels;
    result.prefill_ms = static_cast<double>(audio.sample_rate.value()) / 1000;
    result.decode_ms = audio.samples.size();
    result.segments.push_back(
        {0, static_cast<double>(audio.samples.size() / audio.channels) / audio.sample_rate.value(),
         result.text, result.token_ids});
    return result;
}

class AudioFixture final : public IModel,
                           public IAudioToAudio,
                           public ISpectrogramToAudio,
                           public ITextToAudio,
                           public ITextAudioTokenHistoryToAudio,
                           public IBatchTextAudioTokenHistoryToAudio,
                           public ITextToSpeech,
                           public IAudioCodebookTokensToAudio,
                           public IAudioToCodecTokens,
                           public ICodecTokensToAudio,
                           public ISpeechTranscription,
                           public ISpeechTranslation,
                           public IAudioLanguageIdentification,
                           public IAudioToClassScores,
                           public IAudioToTimedLabels,
                           public ISpeechToSpeechResponse,
                           public IBatchSpeechTranscription,
                           public IBatchSpeechTranslation,
                           public IMixedBatchSpeechToText,
                           public IBatchTextToAudio,
                           public IBatchTextToSpeech {
  public:
    explicit AudioFixture(std::string mode) : mode_(std::move(mode)) {}
    const char* task() const noexcept override { return mode_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        if (mode_ == "audio_to_audio" || mode_ == "audio_to_audio_nonfinite_output" ||
            mode_ == "audio_to_audio_empty_output")
            return {bind<IAudioToAudio>(*this, fields_for(IAudioToAudio::kTask))};
        if (mode_ == "spectrogram_only")
            return {bind<ISpectrogramToAudio>(*this)};
        if (mode_ == "asr_only" || mode_ == "asr_new_tokens")
            return {bind<ISpeechTranscription>(*this, fields_for(ISpeechTranscription::kTask))};
        if (mode_ == "history_single_only")
            return {bind<ITextAudioTokenHistoryToAudio>(
                *this, fields_for(ITextAudioTokenHistoryToAudio::kTask))};
        if (mode_ == "audio_single_only")
            return {bind<ITextToAudio>(*this, fields_for(ITextToAudio::kTask)),
                    bind<ITextToSpeech>(*this, fields_for(ITextToSpeech::kTask))};
        if (mode_ == "batch_audio_only")
            return {bind<IBatchTextToAudio>(*this, fields_for(IBatchTextToAudio::kTask))};
        if (mode_ == "batch_speech_only")
            return {bind<IBatchTextToSpeech>(*this, fields_for(IBatchTextToSpeech::kTask))};
        if (mode_ == IAudioToCodecTokens::kTask || mode_ == "bad_codec_packet" ||
            mode_ == "bad_codec_pcm") {
            static const ConfigField fields[] = {
                {"num_codebooks", ConfigKind::I64, int64_t{0}, "Codebook count"}};
            return {bind<IAudioToCodecTokens>(*this, fields), bind<ICodecTokensToAudio>(*this)};
        }
        if (mode_ == "codec_only")
            return {bind<IAudioCodebookTokensToAudio>(*this)};
        return {
            bind<ITextToAudio>(*this, fields_for(ITextToAudio::kTask)),
            bind<ITextAudioTokenHistoryToAudio>(*this,
                                                fields_for(ITextAudioTokenHistoryToAudio::kTask)),
            bind<IBatchTextAudioTokenHistoryToAudio>(
                *this, fields_for(IBatchTextAudioTokenHistoryToAudio::kTask)),
            bind<ITextToSpeech>(*this, fields_for(ITextToSpeech::kTask)),
            bind<ISpeechTranscription>(*this, fields_for(ISpeechTranscription::kTask)),
            bind<ISpeechTranslation>(*this, fields_for(ISpeechTranslation::kTask)),
            bind<IAudioLanguageIdentification>(*this,
                                               fields_for(IAudioLanguageIdentification::kTask)),
            bind<IAudioToClassScores>(*this, fields_for(IAudioToClassScores::kTask)),
            bind<IAudioToTimedLabels>(*this, fields_for(IAudioToTimedLabels::kTask)),
            bind<ISpeechToSpeechResponse>(*this, fields_for(ISpeechToSpeechResponse::kTask)),
            bind<IBatchSpeechTranscription>(*this, fields_for(IBatchSpeechTranscription::kTask)),
            bind<IBatchSpeechTranslation>(*this, fields_for(IBatchSpeechTranslation::kTask)),
            bind<IMixedBatchSpeechToText>(*this, fields_for(IMixedBatchSpeechToText::kTask)),
            bind<IBatchTextToAudio>(*this, fields_for(IBatchTextToAudio::kTask)),
            bind<IBatchTextToSpeech>(*this, fields_for(IBatchTextToSpeech::kTask))};
    }
    trtmc::Span<const ConfigField> fields_for(std::string_view task) const {
        if (((mode_ == "asr_only" || mode_ == "asr_new_tokens") &&
             task != ISpeechTranscription::kTask) ||
            (mode_ == "history_single_only" && task != ITextAudioTokenHistoryToAudio::kTask) ||
            (mode_ == "audio_single_only" && task != ITextToAudio::kTask &&
             task != ITextToSpeech::kTask) ||
            (mode_ == "batch_audio_only" && task != IBatchTextToAudio::kTask) ||
            (mode_ == "batch_speech_only" && task != IBatchTextToSpeech::kTask))
            throw UnsupportedTask("audio fixture Task is disabled");
        if (task == IAudioLanguageIdentification::kTask || task == IAudioToClassScores::kTask)
            return {};
        if (task == ITextAudioTokenHistoryToAudio::kTask ||
            task == IBatchTextAudioTokenHistoryToAudio::kTask) {
            static const ConfigField declared[] = {
                {"gain", ConfigKind::F64, ConfigValue{1.0}, "Output gain"},
                {"normalize", ConfigKind::Bool, ConfigValue{true}, "Boolean marker"}};
            return declared;
        }
        if (task == ITextToAudio::kTask || task == IBatchTextToAudio::kTask) {
            static const ConfigField declared[] = {
                {"gain", ConfigKind::F64, ConfigValue{1.0}, "Output gain"},
                {"preset", ConfigKind::String, ConfigValue{std::string_view{}}, "Preset"}};
            return declared;
        }
        if (task == ITextToSpeech::kTask || task == IBatchTextToSpeech::kTask) {
            static const ConfigField declared[] = {
                {"gain", ConfigKind::F64, ConfigValue{1.0}, "Output gain"},
                {"speaker", ConfigKind::I64, ConfigValue{std::int64_t{0}}, "Speaker index"},
                {"normalize", ConfigKind::Bool, ConfigValue{true}, "Text normalization"}};
            return declared;
        }
        if (task == IAudioToAudio::kTask || task == ISpeechToSpeechResponse::kTask) {
            static const ConfigField declared[] = {
                {"gain", ConfigKind::F64, ConfigValue{1.0}, "Output gain"}};
            return declared;
        }
        if (task == IAudioToTimedLabels::kTask) {
            static const ConfigField declared[] = {
                {"gain", ConfigKind::F64, ConfigValue{1.0}, "Frame score gain"}};
            return declared;
        }
        if (task == ISpeechTranscription::kTask || task == ISpeechTranslation::kTask) {
            if (mode_ == "asr_new_tokens") {
                static const ConfigField declared[] = {
                    {"suffix", ConfigKind::String, ConfigValue{std::string_view{"!"}},
                     "Transcript suffix"},
                    {"max_new_tokens", ConfigKind::I64, ConfigValue{std::int64_t{224}},
                     "Output token limit"}};
                return declared;
            }
            static const ConfigField declared[] = {
                {"suffix", ConfigKind::String, ConfigValue{std::string_view{"!"}},
                 "Transcript suffix"},
                {"max_output_tokens", ConfigKind::I64, ConfigValue{std::int64_t{224}},
                 "Output token limit"}};
            return declared;
        }
        static const ConfigField declared[] = {{"suffix", ConfigKind::String,
                                                ConfigValue{std::string_view{"!"}},
                                                "Transcript suffix"}};
        return declared;
    }

    AudioResult run(const AudioToAudioRequest& input, ConfigView config) override {
        ++audio_conversion_calls_;
        const auto options = parse(config, IAudioToAudio::kTask);
        const auto& audio = input.audio;
        AudioResult result;
        for (float sample : audio.samples)
            result.samples.push_back(static_cast<float>(sample * options.gain));
        if (mode_ == "audio_to_audio_nonfinite_output")
            result.samples.front() = std::numeric_limits<float>::infinity();
        if (mode_ == "audio_to_audio_empty_output")
            result.samples.clear();
        result.sample_rate = 24000;
        result.channels = audio.channels;
        result.setup_ms = audio.sample_rate.value() / 1000.0;
        result.inference_ms = audio_conversion_calls_;
        return result;
    }

    AudioResult run(const SpectrogramToAudioRequest& input, ConfigView config) override {
        validate_config({}, config);
        AudioResult result;
        result.samples.assign(input.spectrogram.values.begin(), input.spectrogram.values.end());
        result.sample_rate = 22050;
        result.channels = 1;
        result.setup_ms = input.spectrogram.rows;
        result.inference_ms = input.spectrogram.columns;
        return result;
    }
    AudioResult run(const TextToAudioRequest& input, ConfigView config) override {
        const auto options = parse(config, ITextToAudio::kTask);
        ++single_audio_;
        return generated({static_cast<float>(input.prompt.size()) / 100,
                          static_cast<float>(options.preset.size()) / 100, 0.25F, -0.25F},
                         options);
    }
    AudioResult run(const TextToSpeechRequest& input, ConfigView config) override {
        const auto lang = resolve(input.language);
        const auto options = parse(config, ITextToSpeech::kTask);
        ++single_speech_;
        return generated({static_cast<float>(input.text.size()) / 100,
                          static_cast<float>(options.speaker) / 10, lang == "en" ? 0.1F : 0.2F,
                          options.normalize ? 0.25F : 0.0F},
                         options);
    }
    CodecTokenPacket run(const AudioToCodecTokensRequest& r, ConfigView config) override {
        const auto& a = r.audio;
        for (const auto& field : config) {
            auto count = std::get<int64_t>(field.value);
            if (count != 0 && count != a.channels)
                throw ConfigError("fixture uses one codebook per channel");
        }
        CodecTokenPacket packet;
        packet.codec_id = "fixture-codec-v1";
        packet.audio_frames = a.samples.size() / a.channels;
        packet.frames = packet.audio_frames / 2 + packet.audio_frames % 2;
        packet.codebooks = packet.channels = a.channels;
        packet.sample_rate = a.sample_rate.value_or(24000);
        for (std::uint32_t channel = 0; channel < a.channels; ++channel) {
            for (std::uint64_t frame = 0; frame < packet.frames; ++frame) {
                const float x = a.samples[2 * frame * a.channels + channel];
                if (!std::isfinite(x) || x < -1 || x > 1)
                    throw std::invalid_argument("fixture PCM is outside [-1,1]");
                packet.tokens.push_back(static_cast<std::int32_t>(std::lround(x * 1024)));
            }
        }
        if (mode_ == "bad_codec_packet")
            ++packet.audio_frames;
        return packet;
    }
    AudioResult run(const CodecTokensToAudioRequest& r, ConfigView) override {
        const auto& p = r.packet;
        if (p.codec_id != "fixture-codec-v1" || p.codes.codebooks != p.channels ||
            p.codes.frames != p.audio_frames / 2 + p.audio_frames % 2)
            throw std::invalid_argument("incompatible fixture codec packet");
        AudioResult audio;
        audio.sample_rate = p.sample_rate;
        audio.channels = p.channels;
        for (uint64_t i = 0; i < p.audio_frames; ++i)
            for (uint32_t channel = 0; channel < p.channels; ++channel)
                audio.samples.push_back(
                    static_cast<float>(p.codes.tokens[channel * p.codes.frames + i / 2]) / 1024);
        if (mode_ == "bad_codec_pcm")
            audio.samples.pop_back();
        return audio;
    }
    AudioResult run(const AudioCodebookTokensToAudioRequest& input, ConfigView config) override {
        validate_config({}, config);
        for (const auto token : input.codes.tokens)
            if (token < 0 || token > 255)
                throw std::invalid_argument("fixture codec token out of range");
        AudioResult result;
        result.samples.assign(input.codes.tokens.begin(), input.codes.tokens.end());
        // Expose both dimensions separately so the codec fixture detects a transpose.
        result.setup_ms = static_cast<double>(input.codes.codebooks);
        result.inference_ms = static_cast<double>(input.codes.frames);
        result.sample_rate = 24000;
        result.channels = 1;
        return result;
    }

    AudioResult run(const TextAudioTokenHistoryToAudioRequest& input, ConfigView config) override {
        validate_history(input.history);
        const auto options = history_options(config, ITextAudioTokenHistoryToAudio::kTask);
        auto result = history_output(input.prompt, input.history, options);
        result.setup_ms = ++history_single_;
        result.inference_ms = single_audio_;
        return result;
    }
    TextResult run(const SpeechTranscriptionRequest& input, ConfigView config) override {
        const auto options = parse(config, ISpeechTranscription::kTask);
        const auto audio = resolve_audio(input.audio);
        ++single_asr_;
        auto text = "asr:" + std::string(input.source_language.value_or("auto")) + options.suffix;
        if (mode_ == "asr_new_tokens")
            text += ":" + std::to_string(options.max_output_tokens);
        auto result = transcript(std::move(text), audio,
                                 {single_asr_, static_cast<std::int32_t>(*audio.sample_rate),
                                  static_cast<std::int32_t>(audio.channels)});
        for (const auto& entry : config)
            if (entry.name == "max_output_tokens" || entry.name == "max_new_tokens")
                result.decode_ms = static_cast<double>(options.max_output_tokens);
        return result;
    }
    TextResult run(const SpeechTranslationRequest& input, ConfigView config) override {
        const auto target = resolve(input.target_language);
        const auto options = parse(config, ISpeechTranslation::kTask);
        const auto audio = resolve_audio(input.audio);
        ++single_translation_;
        auto result =
            transcript("translate:" + std::string(input.source_language.value_or("auto")) + "->" +
                           target + options.suffix,
                       audio, {single_translation_, 2, 3});
        for (const auto& entry : config)
            if (entry.name == "max_output_tokens")
                result.decode_ms = static_cast<double>(options.max_output_tokens);
        return result;
    }
    LabelScoresResult run(const AudioLanguageIdentificationRequest& input,
                          ConfigView config) override {
        (void)resolve_audio(input.audio);
        (void)parse(config, IAudioLanguageIdentification::kTask);
        LabelScoresResult result{
            {0.75F, 0.25F}, {"en", "fr"}, ScoreKind::Probability, "fixture_languages"};
        if (mode_ == "bad_labels")
            result.labels.clear();
        return result;
    }
    LabelScoresResult run(const AudioToClassScoresRequest& input, ConfigView config) override {
        (void)resolve_audio(input.audio);
        (void)parse(config, IAudioToClassScores::kTask);
        // Sound events, not languages, and multi-label: raw logits that do not
        // sum to one, over a vocabulary the family names itself.
        LabelScoresResult result{
            {1.5F, -0.25F, -3.0F}, {"Speech", "Music", "Silence"}, ScoreKind::Logit, ""};
        if (mode_ == "bad_labels")
            result.labels[1].clear();
        return result;
    }
    TimedLabelsResult run(const AudioToTimedLabelsRequest& input, ConfigView config) override {
        const auto audio = resolve_audio(input.audio);
        const auto options = parse(config, IAudioToTimedLabels::kTask);
        // Two anonymous speakers over three 10 ms frames: speaker 1 overlaps
        // both turns of speaker 0, and the scores stay raw per-label logits.
        TimedLabelsResult result;
        result.labels = {"speaker_0", "speaker_1"};
        result.intervals = {{0.0, 0.01, 0}, {0.01, 0.03, 1}, {0.02, 0.03, 0}};
        const auto gain = static_cast<float>(options.gain);
        result.frame_scores = {2.0F * gain, -1.0F * gain, -1.0F * gain,
                               3.0F * gain, 1.0F * gain,  4.0F * gain};
        result.frame_count = 3;
        result.frame_seconds = 0.01;
        result.score_kind = ScoreKind::Logit;
        result.setup_ms = audio.channels;
        result.inference_ms = static_cast<double>(audio.samples.size());
        damage_timed_labels(result);
        return result;
    }
    AudioResult run(const SpeechToSpeechResponseRequest& input, ConfigView config) override {
        const auto options = parse(config, ISpeechToSpeechResponse::kTask);
        const auto audio = resolve_audio(input.audio);
        AudioResult output;
        for (auto i = audio.samples.size(); i > 0; --i)
            output.samples.push_back(audio.samples[i - 1] * static_cast<float>(options.gain));
        output.sample_rate = *audio.sample_rate;
        output.channels = audio.channels;
        output.inference_ms = 4;
        return output;
    }
    BatchTextResult run_batch(const BatchSpeechTranscriptionRequest& input) override {
        std::vector<Options> options;
        std::vector<AudioView> audios;
        for (const auto& item : input.items) {
            options.push_back(parse(item.config, IBatchSpeechTranscription::kTask));
            audios.push_back(resolve_audio(item.input.audio));
        }
        ++batch_asr_;
        BatchTextResult output;
        for (std::size_t i = 0; i < input.items.size(); ++i) {
            const auto& request = input.items[i].input;
            output.push_back(
                transcript("batch_asr:" + std::string(request.source_language.value_or("auto")) +
                               options[i].suffix,
                           audios[i], {batch_asr_, static_cast<std::int32_t>(i), single_asr_}));
        }
        return output;
    }
    BatchTextResult run_batch(const BatchSpeechTranslationRequest& input) override {
        std::vector<Options> options;
        std::vector<std::string> targets;
        std::vector<AudioView> audios;
        for (const auto& item : input.items) {
            options.push_back(parse(item.config, IBatchSpeechTranslation::kTask));
            targets.push_back(resolve(item.input.target_language));
            audios.push_back(resolve_audio(item.input.audio));
        }
        ++batch_translation_;
        BatchTextResult output;
        for (std::size_t i = 0; i < input.items.size(); ++i) {
            const auto& request = input.items[i].input;
            output.push_back(transcript(
                "batch_translate:" + std::string(request.source_language.value_or("auto")) + "->" +
                    targets[i] + options[i].suffix,
                audios[i],
                {batch_translation_, static_cast<std::int32_t>(i), single_translation_}));
        }
        return output;
    }

    BatchTextResult run_batch(const MixedBatchSpeechToTextRequest& input) override {
        std::vector<AudioView> audios;
        std::vector<std::string> prepared;
        for (const auto& item : input.items) {
            const auto options = parse(item.config, IMixedBatchSpeechToText::kTask);
            if (const auto* asr = std::get_if<SpeechTranscriptionRequest>(&item.input)) {
                audios.push_back(resolve_audio(asr->audio));
                prepared.push_back(
                    "mixed_asr:" + std::string(asr->source_language.value_or("auto")) +
                    options.suffix);
            } else {
                const auto& translation = std::get<SpeechTranslationRequest>(item.input);
                audios.push_back(resolve_audio(translation.audio));
                prepared.push_back(
                    "mixed_translate:" + std::string(translation.source_language.value_or("auto")) +
                    "->" + resolve(translation.target_language) + options.suffix);
            }
        }
        ++mixed_calls_;
        BatchTextResult output;
        for (std::size_t i = 0; i < prepared.size(); ++i)
            output.push_back(transcript(std::move(prepared[i]), audios[i],
                                        {mixed_calls_, static_cast<std::int32_t>(i), single_asr_,
                                         single_translation_, batch_asr_, batch_translation_}));
        return output;
    }

    BatchAudioResult run_batch(const BatchTextAudioTokenHistoryToAudioRequest& input) override {
        validate_history(input.history);
        std::vector<Options> options;
        for (size_t index = 0; index < input.items.size(); ++index) {
            try {
                options.push_back(history_options(input.items[index].config,
                                                  IBatchTextAudioTokenHistoryToAudio::kTask));
            } catch (const ConfigError& error) {
                throw ConfigError("batch item[" + std::to_string(index) + "]: " + error.what());
            }
        }
        if (mode_ == "history_uniform_gain")
            for (size_t index = 1; index < options.size(); ++index)
                if (options[index].gain != options.front().gain)
                    throw ConfigError("history fixture batch requires uniform gain");
        ++history_batch_;
        if (mode_ == "history_execution_error")
            throw std::runtime_error("history fixture execution failed");
        BatchAudioResult output;
        for (size_t index = 0; index < input.items.size(); ++index) {
            auto result =
                history_output(input.items[index].input.prompt, input.history, options[index]);
            result.samples.resize(10 + index, 0); // Actual unequal lengths, not batch padding.
            result.setup_ms = history_batch_;
            result.inference_ms = history_single_;
            if (mode_ == "history_bad_pcm" && index == 1)
                result.channels = 0;
            output.push_back(std::move(result));
        }
        if (mode_ == "history_bad_count")
            output.pop_back();
        return output;
    }

    BatchAudioResult run_batch(const BatchTextToAudioRequest& input) override {
        std::vector<Options> options;
        for (const auto& item : input.items)
            options.push_back(parse(item.config, IBatchTextToAudio::kTask));
        if (mode_ == "uniform_preset") {
            for (std::size_t i = 1; i < options.size(); ++i)
                if (options[i].preset != options[0].preset)
                    throw ConfigError("fixture native batch requires one resolved preset");
        }
        ++batch_audio_;
        BatchAudioResult result;
        for (std::size_t i = 0; i < input.items.size(); ++i) {
            auto audio = batch_output(i, batch_audio_, single_audio_);
            audio.samples[0] = static_cast<float>(input.items[i].input.prompt.size()) / 100;
            audio.samples[1] = static_cast<float>(options[i].preset.size()) / 100;
            for (auto& sample : audio.samples)
                sample *= static_cast<float>(options[i].gain);
            result.push_back(std::move(audio));
        }
        return finish_generated_batch(std::move(result));
    }
    BatchAudioResult run_batch(const BatchTextToSpeechRequest& input) override {
        std::vector<Options> options;
        std::vector<std::string> languages;
        for (const auto& item : input.items) {
            options.push_back(parse(item.config, IBatchTextToSpeech::kTask));
            languages.push_back(resolve(item.input.language));
        }
        ++batch_speech_;
        BatchAudioResult result;
        for (std::size_t i = 0; i < input.items.size(); ++i) {
            auto audio = batch_output(i, batch_speech_, single_speech_);
            audio.samples[0] = static_cast<float>(input.items[i].input.text.size()) / 100;
            audio.samples[1] = static_cast<float>(options[i].speaker) / 10;
            audio.samples[2] = languages[i] == "en" ? 0.1F : 0.2F;
            audio.samples[3] = options[i].normalize ? 0.25F : 0;
            for (auto& sample : audio.samples)
                sample *= static_cast<float>(options[i].gain);
            result.push_back(std::move(audio));
        }
        return finish_generated_batch(std::move(result));
    }

  private:
    // Each mode breaks exactly one promise of the timed-labels contract.
    void damage_timed_labels(TimedLabelsResult& result) const {
        if (mode_ == "bad_labels")
            result.labels[1].clear();
        if (mode_ == "timed_unknown_label")
            result.intervals[1].label = 2;
        if (mode_ == "timed_unordered")
            std::swap(result.intervals[0], result.intervals[1]);
        if (mode_ == "timed_overlap")
            result.intervals[0].end_seconds = 0.025;
        if (mode_ == "timed_empty_interval")
            result.intervals[0].end_seconds = result.intervals[0].start_seconds;
        if (mode_ == "timed_frame_shape")
            result.frame_scores.pop_back();
        if (mode_ == "timed_frame_seconds")
            result.frame_seconds = 0;
        if (mode_ == "timed_frames_without_scores")
            result.frame_scores.clear();
        if (mode_ == "timed_nan_score")
            result.frame_scores[4] = std::numeric_limits<float>::quiet_NaN();
        if (mode_ == "timed_infinite_score")
            result.frame_scores[4] = std::numeric_limits<float>::infinity();
        // The fixture's logits run from -1 to 4, outside a probability's range.
        if (mode_ == "timed_probability_range")
            result.score_kind = ScoreKind::Probability;
        if (mode_ == "timed_probabilities") {
            result.score_kind = ScoreKind::Probability;
            result.frame_scores = {1.0F, 0.0F, 0.0F, 0.75F, 0.5F, 1.0F};
        }
        if (mode_ == "timed_intervals_only") {
            result.frame_scores.clear();
            result.frame_count = 0;
            result.frame_seconds = 0;
        }
    }
    BatchAudioResult finish_generated_batch(BatchAudioResult result) const {
        if (mode_ == "batch_execution_error")
            throw std::runtime_error("fixture native batch execution failed");
        if (mode_ == "bad_generated_count" && !result.empty())
            result.pop_back();
        if (mode_ == "bad_generated_metadata" && !result.empty())
            result.back().channels = 0;
        if (mode_ == "bad_generated_rate" && !result.empty())
            result.back().sample_rate = 0;
        if (mode_ == "bad_generated_frame" && !result.empty()) {
            result.back().channels = 2;
            if (result.back().samples.size() % 2 == 0)
                result.back().samples.pop_back();
        }
        if (mode_ == "empty_generated_item" && !result.empty())
            result.back().samples.clear();
        return result;
    }
    static AudioResult batch_output(std::size_t index, std::int32_t batch_calls,
                                    std::int32_t single_calls) {
        AudioResult result;
        result.channels = index % 2 ? 2 : 1;
        result.sample_rate = index % 2 ? 16000 : 24000;
        result.samples.assign((index + 4) * result.channels, -0.25F);
        // Protocol-only observable counters, not measurements or model audio.
        result.setup_ms = batch_calls;
        result.inference_ms = single_calls;
        return result;
    }
    static void validate_history(const SemanticAcousticHistoryView& history) {
        if (history.semantic_tokens.empty() || history.coarse_tokens.codebooks != 2 ||
            history.fine_tokens.codebooks != 8 || history.coarse_tokens.frames == 0 ||
            history.fine_tokens.frames == 0)
            throw std::invalid_argument(
                "fixture requires nonempty semantic and 2/8 acoustic history");
        const auto vocabulary = [](trtmc::Span<const std::int32_t> values, std::int32_t limit) {
            for (const auto id : values)
                if (id < 0 || id >= limit)
                    throw std::invalid_argument("token history is outside the fixture vocabulary");
        };
        vocabulary(history.semantic_tokens, 10000);
        vocabulary(history.coarse_tokens.tokens, 1024);
        vocabulary(history.fine_tokens.tokens, 1024);
    }
    Options history_options(ConfigView config, std::string_view task) const {
        for (const auto& entry : config)
            if (entry.name == "voice_preset" || entry.name == "preset")
                throw ConfigError("preset conflicts with explicit token history");
        return parse(config, task);
    }
    static AudioResult history_output(std::string_view prompt,
                                      const SemanticAcousticHistoryView& history,
                                      const Options& options) {
        const auto semantic = history.semantic_tokens;
        const auto coarse = history.coarse_tokens;
        const auto fine = history.fine_tokens;
        std::vector<float> samples{
            static_cast<float>(semantic[0]),
            static_cast<float>(semantic[semantic.size() - 1]),
            static_cast<float>(coarse.tokens[0]),
            static_cast<float>(coarse.tokens[coarse.frames]),
            static_cast<float>(coarse.tokens[coarse.tokens.size() - 1]),
            static_cast<float>(fine.tokens[0]),
            static_cast<float>(fine.tokens[(fine.codebooks - 1) * fine.frames]),
            static_cast<float>(fine.tokens[fine.tokens.size() - 1]),
            static_cast<float>(prompt.size()),
            options.normalize ? 1.0F : 0.0F};
        for (auto& sample : samples)
            sample *= static_cast<float>(options.gain);
        return {std::move(samples), 24000, 1, 0, 0};
    }
    AudioView resolve_audio(AudioView input) const {
        if (!input.sample_rate) {
            if (mode_ == "explicit_sample_rate")
                throw std::invalid_argument("fixture bundle has no input sample-rate default");
            input.sample_rate = 16000;
        }
        return input;
    }
    std::string resolve(const std::optional<std::string_view>& language) const {
        if (language)
            return std::string(*language);
        if (mode_ == "explicit_languages")
            throw std::invalid_argument("fixture bundle has no language default");
        return "en";
    }
    AudioResult generated(std::vector<float> samples, const Options& options) const {
        if (mode_ == "artifact_audio" || mode_ == "artifact_audio_empty_last") {
            const auto call = single_audio_ + single_speech_;
            samples[0] = static_cast<float>(call) / 8;
            if (mode_ == "artifact_audio_empty_last" && call == 3)
                samples.clear();
        }
        for (auto& sample : samples)
            sample *= static_cast<float>(options.gain);
        return {std::move(samples), 24000, mode_ == "bad_audio" ? 0U : 2U, 1, 2};
    }
    Options parse(ConfigView config, std::string_view task) const {
        const auto fields = fields_for(task);
        Options options;
        const auto assign = [&](std::string_view name, const ConfigValue& value) {
            if (name == "gain")
                options.gain = std::get<double>(value);
            if (name == "speaker")
                options.speaker = std::get<std::int64_t>(value);
            if (name == "normalize")
                options.normalize = std::get<bool>(value);
            if (name == "preset")
                options.preset = std::get<std::string_view>(value);
            if (name == "suffix")
                options.suffix = std::get<std::string_view>(value);
            if (name == "max_output_tokens" || name == "max_new_tokens")
                options.max_output_tokens = std::get<std::int64_t>(value);
        };
        for (const auto& field : fields)
            assign(field.name, *field.default_value);
        std::set<std::string_view> seen;
        for (const auto& entry : config) {
            const auto field =
                std::find_if(fields.begin(), fields.end(),
                             [&](const ConfigField& field) { return field.name == entry.name; });
            if (field == fields.end())
                throw ConfigError("unknown audio config");
            if (!seen.insert(entry.name).second)
                throw ConfigError("duplicate audio config");
            if (config_kind(entry.value) != field->kind)
                throw ConfigError("wrong audio config type");
            assign(entry.name, entry.value);
        }
        if (!std::isfinite(options.gain) || options.gain < 0)
            throw ConfigError("gain must be finite and nonnegative");
        if (options.speaker < 0 || options.speaker > 1)
            throw ConfigError("fixture supports two speaker indices");
        return options;
    }
    std::string mode_;
    std::int32_t single_asr_{0}, single_translation_{0}, batch_asr_{0}, batch_translation_{0},
        mixed_calls_{0};
    std::int32_t single_audio_{0}, single_speech_{0}, batch_audio_{0}, batch_speech_{0};
    std::int32_t audio_conversion_calls_{0};
    std::int32_t history_single_{0}, history_batch_{0};
};
class FrameFeaturesFixture final : public IModel, public IAudioToFrameFeatures {
  public:
    explicit FrameFeaturesFixture(std::string mode) : mode_(std::move(mode)) {}
    const char* task() const noexcept override { return mode_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        return {bind<IAudioToFrameFeatures>(*this)};
    }
    AudioFrameFeaturesResult run(const AudioToFrameFeaturesRequest& request, ConfigView) override {
        if (request.audio.samples.empty())
            throw std::invalid_argument("fixture needs PCM");
        AudioFrameFeaturesResult result;
        result.features = {{request.audio.samples[0] + static_cast<float>(++calls_),
                            static_cast<float>(request.audio.channels),
                            request.audio.samples[request.audio.samples.size() - 1], 4, 5, 6},
                           2,
                           3};
        result.sample_rate = request.audio.sample_rate.value_or(16000);
        result.frame_stride_samples = 80;
        result.first_frame_center_samples = 39.5;
        if (mode_ == "frame_features_bad_shape")
            result.features.values.pop_back();
        if (mode_ == "frame_features_bad_grid")
            result.frame_stride_samples = 0;
        if (mode_ == "frame_features_bad_rate")
            result.sample_rate = 0;
        if (mode_ == "frame_features_nonfinite")
            result.features.values[0] = std::numeric_limits<float>::infinity();
        return result;
    }

  private:
    std::string mode_;
    unsigned calls_{0};
};
class DeclaredHistoryOnly final : public IModel {
  public:
    const char* task() const noexcept override { return "history_declared_only"; }
    std::vector<TaskInstance> task_bindings() override { return {}; }
};
} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().family != "audio_fixture")
        throw std::invalid_argument("unexpected audio fixture family");
    if (context.reader.info().task == "history_declared_only")
        return new DeclaredHistoryOnly;
    if (context.reader.info().task.find("frame_features") == 0)
        return new FrameFeaturesFixture(context.reader.info().task);
    return new AudioFixture(context.reader.info().task);
}
