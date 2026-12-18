/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/audio.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

namespace {
int failures;
void check(bool passed, const char* label) {
    if (!passed) {
        std::cerr << "FAIL: " << label << '\n';
        ++failures;
    }
}
template <class Function>
bool rejects(Function function, trtmc_status code) {
    try {
        function();
    } catch (const trtmc::Error& error) {
        return error.code() == code;
    }
    return false;
}
void write_bundle(const std::filesystem::path& path, const std::string& mode) {
    const unsigned char magic[] = {'B', 'U', 'N', 'D', 'L', 'E', 1, 0};
    const std::string header =
        "{\"format\":1,\"family\":\"audio_fixture\",\"task\":\"" + mode +
        "\",\"backend\":\"fake\",\"sections\":{\"engine.plan\":{\"offset\":0,\"length\":4}}}";
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.write(reinterpret_cast<const char*>(magic), sizeof(magic));
    for (unsigned shift = 0; shift < 64; shift += 8)
        output.put(static_cast<char>((static_cast<std::uint64_t>(header.size()) >> shift) & 255U));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write("PLAN", 4);
}

void test_spectrogram(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "audio-spectrogram.bundle";
    write_bundle(path, "spectrogram_only");
    std::vector<float> values{-2.0F, 0.25F, 3.0F, 4.5F, -6.0F, 1.0F};
    auto owned = Model::load(path.string(), options)
                     .task<SpectrogramToAudio>()
                     .run({{{values.data(), values.size()}, 2, 3}});
    check(owned.sample_rate() == 22050 && owned.channels() == 1 && owned.frame_count() == 6 &&
              owned.setup_ms() == 2 && owned.inference_ms() == 3 &&
              std::equal(values.begin(), values.end(), owned.samples().begin()),
          "spectrogram axes and raw values reach family without shared normalization");
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<SpectrogramToAudio>();
    check(model.tasks().size() == 1 && !model.supports<TextToAudio>() &&
              task.config_fields().empty(),
          "spectrogram synthesis is distinct from text-conditioned audio generation");
    check(rejects([&] { (void)task.run({{{values.data(), values.size()}, 3, 3}}); },
                  TRTMC_INVALID_ARGUMENT),
          "spectrogram shape/count mismatch rejected");
    check(rejects([&] { (void)task.run({{{nullptr, values.size()}, 2, 3}}); },
                  TRTMC_INVALID_ARGUMENT),
          "spectrogram null storage rejected");
    check(rejects([&] { (void)task.run({{{values.data(), values.size()}, UINT64_MAX, 2}}); },
                  TRTMC_INVALID_ARGUMENT),
          "spectrogram shape overflow rejected");
    check(rejects(
              [&] {
                  (void)task.run({{{values.data(), values.size()}, 2, 3}}, {{"normalize", true}});
              },
              TRTMC_INVALID_CONFIG),
          "undeclared spectrogram normalization option rejected");
    values.clear();
    check(owned.samples()[0] == -2 && owned.samples()[5] == 1,
          "spectrogram audio owns PCM after request and temporary model destruction");
    std::filesystem::remove(path);
}

void test_audio_to_audio(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "audio-to-audio.bundle";
    write_bundle(path, "audio_to_audio");
    const float pcm[] = {-0.25F, 0.5F, 0.75F, -0.5F};
    const AudioView input{{pcm, 4}, 16000, 2};
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<AudioToAudio>();
    const auto fields = task.config_fields();
    check(model.tasks().size() == 1 && !model.supports<SpeechToSpeechResponse>() &&
              fields.size() == 1 && fields[0].name == "gain",
          "audio conversion advertises its own contract and declared config");
    auto output =
        Model::load(path.string(), options).task<AudioToAudio>().run({input}, {{"gain", 0.5}});
    const float expected[] = {-0.125F, 0.25F, 0.375F, -0.25F};
    check(output.sample_rate() == 24000 && output.channels() == 2 && output.frame_count() == 2 &&
              output.setup_ms() == 16 && output.inference_ms() == 1 &&
              std::equal(std::begin(expected), std::end(expected), output.samples().begin()),
          "audio conversion preserves channel order and returns owned PCM and actual metadata");
    const float nan_pcm[] = {std::numeric_limits<float>::quiet_NaN(), 0.0F};
    const float inf = std::numeric_limits<float>::infinity();
    const float positive_inf_pcm[] = {inf, 0.0F};
    const float negative_inf_pcm[] = {-inf, 0.0F};
    for (const AudioView invalid :
         {AudioView{{pcm, 3}, 16000, 2}, AudioView{{pcm, 4}, std::nullopt, 2},
          AudioView{{}, 16000, 2}, AudioView{{nan_pcm, 2}, 16000, 2},
          AudioView{{positive_inf_pcm, 2}, 16000, 2}, AudioView{{negative_inf_pcm, 2}, 16000, 2}}) {
        check(rejects([&] { (void)task.run({invalid}); }, TRTMC_INVALID_ARGUMENT),
              "audio conversion rejects invalid PCM before dispatch");
    }
    check(rejects([&] { (void)task.run({input}, {{"unknown", true}}); }, TRTMC_INVALID_CONFIG),
          "audio conversion rejects undeclared config");
    check(task.run({input}).inference_ms() == 1, "invalid requests never reach the family");
    for (const char* mode : {"audio_to_audio_nonfinite_output", "audio_to_audio_empty_output"}) {
        const auto bad_path = root / (std::string{mode} + ".bundle");
        write_bundle(bad_path, mode);
        const auto bad_task = Model::load(bad_path.string(), options).task<AudioToAudio>();
        check(rejects([&] { (void)bad_task.run({input}); }, TRTMC_INTERNAL_ERROR), mode);
        std::filesystem::remove(bad_path);
    }
    std::filesystem::remove(path);
}

void test_timed_labels(const trtmc::Model& model, trtmc::AudioView audio) {
    const auto task = model.task<trtmc::AudioToTimedLabels>();
    check(task.config_fields().size() == 1 && task.config_fields()[0].name == "gain",
          "timed labels expose only the family's declared config");
    auto timed = task.run({audio}, {{"gain", 2.0}});
    const std::vector<std::string_view> speakers{"speaker_0", "speaker_1"};
    const auto intervals = timed.intervals();
    check(timed.labels() == speakers && timed.vocabulary_id().empty() && intervals.size() == 3 &&
              intervals[0].start_seconds == 0.0 && intervals[0].end_seconds == 0.01 &&
              intervals[0].label == 0 && intervals[1].label == 1 &&
              intervals[1].end_seconds == 0.03 && intervals[2].start_seconds == 0.02,
          "timed labels keep result-local speakers and overlapping turns in start order");
    const auto scores = timed.frame_scores();
    check(scores.rows == 3 && scores.columns == 2 && scores.values.size() == 6 &&
              scores.values[0] == 4.0F && scores.values[3] == 6.0F &&
              timed.frame_seconds() == 0.01 && timed.score_kind() == TRTMC_SCORE_LOGIT,
          "frame scores stay raw [frame, label] logits on a declared frame clock");
    check(timed.setup_ms() == 2 && timed.inference_ms() == 4,
          "timed labels keep the family's timings");
    auto moved = std::move(timed);
    check(moved.intervals().size() == 3 && timed.intervals().empty() &&
              timed.frame_scores().values.empty(),
          "timed labels owner move clears the source views");
    check(rejects([&] { (void)task.run({audio}, {{"threshold", 0.5}}); }, TRTMC_INVALID_CONFIG),
          "timed labels reject undeclared config");
}

void test_timed_label_modes(const std::filesystem::path& root, const trtmc::LoadOptions& options,
                            trtmc::AudioView audio) {
    // Every mode breaks one promise of the contract; the shared layer refuses
    // the family result instead of handing it to the application.
    for (const auto* mode :
         {"bad_labels", "timed_unknown_label", "timed_unordered", "timed_overlap",
          "timed_empty_interval", "timed_frame_shape", "timed_frame_seconds",
          "timed_frames_without_scores", "timed_nan_score", "timed_infinite_score",
          "timed_probability_range"}) {
        const auto path = root / (std::string{"audio-timed-"} + mode + ".bundle");
        write_bundle(path, mode);
        check(rejects(
                  [&] {
                      (void)trtmc::Model::load(path.string(), options)
                          .task<trtmc::AudioToTimedLabels>()
                          .run({audio});
                  },
                  TRTMC_INTERNAL_ERROR),
              mode);
        std::filesystem::remove(path);
    }
    const auto path = root / "audio-timed-intervals-only.bundle";
    write_bundle(path, "timed_intervals_only");
    {
        const auto result = trtmc::Model::load(path.string(), options)
                                .task<trtmc::AudioToTimedLabels>()
                                .run({audio});
        const auto scores = result.frame_scores();
        check(result.intervals().size() == 3 && scores.rows == 0 && scores.columns == 0 &&
                  scores.values.empty() && result.frame_seconds() == 0 && result.score_kind() == 0,
              "timed labels without frame scores report an empty frame matrix");
    }
    std::filesystem::remove(path);
    const auto probabilities = root / "audio-timed-probabilities.bundle";
    write_bundle(probabilities, "timed_probabilities");
    {
        const auto result = trtmc::Model::load(probabilities.string(), options)
                                .task<trtmc::AudioToTimedLabels>()
                                .run({audio});
        const auto scores = result.frame_scores();
        check(result.score_kind() == TRTMC_SCORE_PROBABILITY && scores.values.size() == 6 &&
                  scores.values[0] == 1.0F && scores.values[1] == 0.0F,
              "probability frame scores at both ends of [0, 1] are accepted");
    }
    std::filesystem::remove(probabilities);
}

void test_stateless(const trtmc::Model& model, trtmc::AudioView audio) {
    check(model.tasks().size() == 15, "all stateless audio contracts are discoverable");
    auto generated = model.task<trtmc::TextToAudio>().run({"wind"}, {{"preset", "calm"}});
    check(generated.channels() == 2 && generated.sample_rate() == 24000 &&
              generated.frame_count() == 2,
          "audio output retains stereo rate and scalar sample count");
    check(generated.samples()[0] == 0.04F && generated.samples()[1] == 0.04F,
          "text-to-audio prompt and preset reach family");
    auto spoken = model.task<trtmc::TextToSpeech>().run({"Hello", std::string{"fr"}},
                                                        {{"speaker", 1}, {"normalize", false}});
    check(spoken.samples()[0] == 0.05F && spoken.samples()[1] == 0.1F &&
              spoken.samples()[2] == 0.2F && spoken.samples()[3] == 0,
          "speech text language speaker and normalization remain distinct inputs/config");
    auto default_speech = model.task<trtmc::TextToSpeech>().run({"Hello"});
    check(default_speech.samples()[2] == 0.1F,
          "family supplies declared synthesis language default");
    check(rejects([&] { (void)model.task<trtmc::TextToSpeech>().run({"Hello", std::string{}}); },
                  TRTMC_INVALID_ARGUMENT),
          "empty explicit synthesis language rejected");

    auto transcript =
        model.task<trtmc::SpeechTranscription>().run({audio, std::string{"fr"}}, {{"suffix", "?"}});
    check(transcript.text() == "asr:fr?" && transcript.token_ids()[1] == 16000 &&
              transcript.token_ids()[2] == 2,
          "known source language and stereo input pass through unchanged");
    check(transcript.segments().size() == 1 && transcript.segments()[0].text == "asr:fr?" &&
              transcript.setup_ms() == 2 && transcript.prefill_ms() == 16 &&
              transcript.decode_ms() == 4,
          "transcript segments token IDs and timings preserved");
    auto translated =
        model.task<trtmc::SpeechTranslation>().run({audio, std::string{"de"}, std::string{"fr"}});
    check(translated.text() == "translate:fr->de!", "speech translation keeps both language roles");
    check(model.task<trtmc::SpeechTranslation>().run({audio}).text() == "translate:auto->en!",
          "speech translation family defaults work when languages omitted");
    auto events = model.task<trtmc::AudioToClassScores>().run({audio});
    const std::vector<std::string_view> event_labels{"Speech", "Music", "Silence"};
    check(events.labels() == event_labels && events.scores()[0] == 1.5F &&
              events.kind() == TRTMC_SCORE_LOGIT && events.vocabulary_id().empty(),
          "audio class scores stay raw multi-label logits over named sound events");
    test_timed_labels(model, audio);
    auto language = model.task<trtmc::AudioLanguageIdentification>().run({audio});
    check(language.labels() == std::vector<std::string_view>{"en", "fr"} &&
              language.scores()[0] == 0.75F && language.kind() == TRTMC_SCORE_PROBABILITY &&
              language.vocabulary_id() == "fixture_languages",
          "language IDs scores and score semantics remain human-interpretable");
    auto response = model.task<trtmc::SpeechToSpeechResponse>().run({audio}, {{"gain", 2.0}});
    check(response.channels() == 2 && response.sample_rate() == 16000 &&
              response.samples()[0] == 0.8F,
          "one-shot response owns its actual PCM rate and channels");
    auto moved = std::move(response);
    check(moved.samples()[0] == 0.8F && response.samples().empty(),
          "audio owner move clears source views");
    auto unspecified = audio;
    unspecified.sample_rate.reset();
    check(model.task<trtmc::SpeechTranscription>().run({unspecified}).token_ids()[1] == 16000,
          "omitted input rate uses the family's declared fixed rate");
    check(model.task<trtmc::SpeechToSpeechResponse>().run({unspecified}).sample_rate() == 16000,
          "one-shot speech response preserves the family input-rate default");
    auto explicit_rate = audio;
    explicit_rate.sample_rate = 22050;
    check(model.task<trtmc::SpeechTranscription>().run({explicit_rate}).token_ids()[1] == 22050,
          "explicit input rate is not replaced by the shared layer");
    explicit_rate.sample_rate = 0;
    check(rejects([&] { (void)model.task<trtmc::SpeechTranscription>().run({explicit_rate}); },
                  TRTMC_INVALID_ARGUMENT),
          "explicit zero rate is not an omitted rate");
}

void test_codec_packets(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "codec-packets.bundle";
    write_bundle(path, "audio_to_codec_tokens");
    const float pcm[]{0.25F, -0.5F, 0.25F, -0.5F, 0.75F, 1.0F};
    const AudioToCodecTokensRequest request{{{pcm, 6}, 16000, 2}};
    auto encoded = Model::load(path.string(), options)
                       .task<AudioToCodecTokens>()
                       .run(request, {{"num_codebooks", 2}});
    auto packet = encoded.packet();
    const std::vector<int32_t> expected{256, 768, -512, 1024};
    check(packet.codec_id == "fixture-codec-v1" && packet.audio_frames == 3 &&
              packet.sample_rate == 16000 && packet.channels == 2 && packet.codes.frames == 2 &&
              packet.codes.codebooks == 2 &&
              std::equal(expected.begin(), expected.end(), packet.codes.tokens.begin(),
                         packet.codes.tokens.end()),
          "encoded packet preserves the PCM length, format and codebook-major indices");
    auto model = Model::load(path.string(), options);
    auto decoder = model.task<CodecTokensToAudio>();
    auto bad = packet;
    bad.codec_id = "other-codec";
    check(rejects([&] { (void)decoder.run({bad}); }, TRTMC_INVALID_ARGUMENT),
          "incompatible codec identity rejected");
    bad = packet;
    bad.codes.frames = UINT64_MAX;
    check(rejects([&] { (void)decoder.run({bad}); }, TRTMC_INVALID_ARGUMENT),
          "packet shape overflow rejected");
    bad = packet;
    bad.audio_frames = UINT64_MAX;
    check(rejects([&] { (void)decoder.run({bad}); }, TRTMC_INVALID_ARGUMENT),
          "unrepresentable interleaved sample count rejected");
    alignas(int32_t) unsigned char bytes[20]{};
    bad = packet;
    bad.codes.tokens = {reinterpret_cast<const int32_t*>(bytes + 1), 4};
    check(rejects([&] { (void)decoder.run({bad}); }, TRTMC_INVALID_ARGUMENT),
          "misaligned codec tokens rejected");
    const auto decoded = decoder.run({packet});
    check(decoded.channels() == 2 && decoded.frame_count() == 3 && decoded.sample_rate() == 16000 &&
              std::equal(std::begin(pcm), std::end(pcm), decoded.samples().begin(),
                         decoded.samples().end()),
          "same decoder recovers and trims the final frame");
    const auto bad_encoder = root / "codec-bad-packet.bundle";
    write_bundle(bad_encoder, "bad_codec_packet");
    check(rejects(
              [&] {
                  (void)Model::load(bad_encoder.string(), options)
                      .task<AudioToCodecTokens>()
                      .run(request);
              },
              TRTMC_INTERNAL_ERROR),
          "invalid provider packet rejected");
    const auto bad_decoder = root / "codec-bad-pcm.bundle";
    write_bundle(bad_decoder, "bad_codec_pcm");
    check(rejects(
              [&] {
                  (void)Model::load(bad_decoder.string(), options)
                      .task<CodecTokensToAudio>()
                      .run({packet});
              },
              TRTMC_INTERNAL_ERROR),
          "inconsistent provider PCM length rejected");
}

void test_codec(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "codec.bundle";
    write_bundle(path, "codec_only");
    auto model = Model::load(path.string(), options);
    auto task = model.task<AudioCodebookTokensToAudio>();
    std::int32_t values[]{11, 12, 21, 22, 31, 32};
    const AudioCodebookTokensToAudioRequest request{{{values, 6}, 3, 2}};
    auto result = task.run(request);
    check(result.sample_rate() == 24000 && result.channels() == 1 && result.setup_ms() == 3 &&
              result.inference_ms() == 2 &&
              std::vector<float>(result.samples().begin(), result.samples().end()) ==
                  std::vector<float>{11, 12, 21, 22, 31, 32},
          "codec Task preserves codebook-major order and actual output rate");
    check(!model.supports<TextToAudio>() && !model.supports<TextToSpeech>(),
          "codec-only binding does not imply text generation");
    check(task.config_fields().empty(), "codec options are explicitly declared by the family");
    check(rejects([&] { task.run(request, {{"normalize", true}}); }, TRTMC_INVALID_CONFIG),
          "undeclared codec option rejected");
    auto bad = request;
    bad.codes.frames = 3;
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "codec shape/count mismatch rejected");
    bad.codes = {{}, 3, 0};
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT), "empty codec frames rejected");
    bad.codes = {{values, 6}, UINT64_MAX / 2 + 4, 2};
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT), "codec shape overflow rejected");
    values[0] = -1;
    check(rejects([&] { task.run(request); }, TRTMC_INVALID_ARGUMENT),
          "codec vocabulary remains family-owned");
    values[0] = 11;
    auto retained =
        Model::load(path.string(), options).task<AudioCodebookTokensToAudio>().run(request);
    auto moved = std::move(retained);
    check(moved.samples()[5] == 32 && retained.samples().empty(),
          "codec result owns PCM across moves");
    std::filesystem::remove(path);
}

void test_history(const std::string& path, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    auto model = Model::load(path, options);
    std::int32_t semantic[]{11, 12, 13}, coarse[]{21, 22, 23, 24};
    std::vector<std::int32_t> fine(24);
    for (size_t i = 0; i < fine.size(); ++i)
        fine[i] = static_cast<int32_t>(100 + i);
    const SemanticAcousticHistoryView history{
        {semantic, 3}, {{coarse, 4}, 2, 2}, {{fine.data(), fine.size()}, 8, 3}};
    const TextAudioTokenHistoryToAudioRequest request{"hello", history};
    auto task = model.task<TextAudioTokenHistoryToAudio>();
    auto result = task.run(request);
    const std::vector<float> expected{11, 13, 21, 23, 24, 100, 121, 123, 5, 1};
    check(
        std::vector<float>(result.samples().begin(), result.samples().end()) == expected &&
            result.sample_rate() == 24000 && result.channels() == 1 && result.setup_ms() == 1 &&
            result.inference_ms() == 0,
        "typed history preserves three roles, codebook-major order and independent frame lengths");
    check(semantic[0] == 11 && coarse[3] == 24 && fine[23] == 123,
          "generation must not offset, transpose or mutate caller history");
    check(task.config_fields().size() == 2,
          "history Task discovers its own family options rather than preset-only config");
    check(rejects([&] { task.run(request, {{"voice_preset", "speaker"}}); }, TRTMC_INVALID_CONFIG),
          "family rejects named preset conflict instead of silently dropping typed history");
    check(rejects([&] { task.run(request, {{"gain", 1.0}, {"gain", 0.0}}); }, TRTMC_INVALID_CONFIG),
          "history config duplicates reach family validation");
    auto bad = request;
    bad.history.coarse_tokens.frames = 3;
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "history count/shape mismatch fails");
    bad = request;
    bad.history.fine_tokens = {{}, 8, 0};
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "representable empty history reaches family policy, not an unconditioned fallback");
    coarse[0] = -1;
    check(rejects([&] { task.run(request); }, TRTMC_INVALID_ARGUMENT),
          "history vocabulary is family-owned");
    coarse[0] = 21;
    auto zero = task.run(request, {{"gain", 0.0}, {"normalize", false}});
    check(zero.setup_ms() == 2 && std::all_of(zero.samples().begin(), zero.samples().end(),
                                              [](float value) { return value == 0; }),
          "explicit zero/false is preserved and invalid history/config did not execute");
    auto owned = [&] {
        return Model::load(path, options).task<TextAudioTokenHistoryToAudio>().run(request);
    }();
    semantic[0] = 999;
    coarse[0] = 999;
    fine[0] = 999;
    check(owned.samples()[0] == 11 && owned.samples()[2] == 21 && owned.samples()[5] == 100,
          "PCM result owns values after request mutation and model/proxy release");
}

void test_history_batch(const std::string& path, const trtmc::LoadOptions& options,
                        const std::filesystem::path& root) {
    using namespace trtmc;
    auto model = Model::load(path, options);
    std::int32_t semantic[]{11, 12, 13}, coarse[]{21, 22, 23, 24};
    std::vector<std::int32_t> fine(24);
    for (size_t i = 0; i < fine.size(); ++i)
        fine[i] = static_cast<std::int32_t>(100 + i);
    const SemanticAcousticHistoryView history{
        {semantic, 3}, {{coarse, 4}, 2, 2}, {{fine.data(), fine.size()}, 8, 3}};
    const BatchTextAudioTokenHistoryToAudioRequest request{
        history, {{{"first"}, {}}, {{"second!"}, {{"gain", 0.5}, {"normalize", false}}}}};
    auto task = model.task<BatchTextAudioTokenHistoryToAudio>();
    auto result = task.run(request);
    check(result.size() == 2 && result[0].samples.size() == 10 && result[1].samples.size() == 11 &&
              result[0].sample_rate == 24000 && result[1].channels == 1 &&
              result[0].samples[0] == 11 && result[1].samples[0] == 5.5F &&
              result[0].samples[6] == 121 && result[1].samples[6] == 60.5F &&
              result[0].samples[8] == 5 && result[1].samples[8] == 3.5F &&
              result[1].samples[9] == 0,
          "batch broadcasts exactly one typed history while preserving prompt/config and actual "
          "audio lengths");
    check(result[0].setup_ms == 1 && result[1].setup_ms == 1 && result[0].inference_ms == 0 &&
              result[1].inference_ms == 0,
          "history batch executes one family method with no scalar history calls");
    check(semantic[0] == 11 && coarse[3] == 24 && fine[23] == 123,
          "batch never offsets or modifies caller token histories");
    check(task.config_fields().size() == 2, "batch metadata describes per-item family config");
    auto bad = request;
    bad.items[1].config = {{"voice_preset", "speaker"}};
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_CONFIG),
          "preset conflict rejects a later batch item");
    bad = request;
    bad.items[1].config = {{"normalize", false}, {"normalize", true}};
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_CONFIG),
          "duplicate item options are not merged");
    bad = request;
    bad.items.clear();
    check(rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "empty history batch is not scalar generation");
    fine[0] = 1024;
    check(rejects([&] { task.run(request); }, TRTMC_INVALID_ARGUMENT),
          "shared history vocabulary failure aborts the batch");
    fine[0] = 100;
    check(task.run(request)[0].setup_ms == 2,
          "preflight failures never start a partial history batch");
    for (const auto& mode : {"history_uniform_gain", "history_bad_count", "history_bad_pcm",
                             "history_execution_error"}) {
        const auto file = root / (std::string(mode) + ".bundle");
        write_bundle(file, mode);
        auto fixture = Model::load(file.string(), options);
        check(rejects([&] { fixture.task<BatchTextAudioTokenHistoryToAudio>().run(request); },
                      std::string(mode) == "history_uniform_gain" ? TRTMC_INVALID_CONFIG
                                                                  : TRTMC_INTERNAL_ERROR),
              "unsupported option combination or provider output/execution failure has no partial "
              "success");
    }
    const auto single_path = root / "history_single_only.bundle";
    write_bundle(single_path, "history_single_only");
    auto single = Model::load(single_path.string(), options);
    check(single.supports<TextAudioTokenHistoryToAudio>() &&
              !single.supports<BatchTextAudioTokenHistoryToAudio>(),
          "scalar history support does not imply batch support");
    const auto declared_path = root / "history_declared_only.bundle";
    write_bundle(declared_path, "history_declared_only");
    check(Model::load(declared_path.string(), options).tasks().empty(),
          "history tasks without a bound implementation are not exposed");
    auto owned = Model::load(path, options).task<BatchTextAudioTokenHistoryToAudio>().run(request);
    semantic[0] = coarse[0] = fine[0] = 999;
    check(owned[0].samples[0] == 11 && owned[1].samples[2] == 10.5F && owned[1].samples[5] == 50,
          "batch PCM owns data after caller history changes and model/proxy release");
}

void test_batches(const std::string& path, const trtmc::LoadOptions& options,
                  trtmc::AudioView audio) {
    const auto model = trtmc::Model::load(path, options);
    const auto asr = model.task<trtmc::BatchSpeechTranscription>();
    auto output = asr.run(
        {{{{audio, std::string{"en"}}, {{"suffix", "?"}}}, {{audio, std::string{"fr"}}, {}}}});
    check(output.size() == 2 && output[0].text == "batch_asr:en?" &&
              output[1].text == "batch_asr:fr!",
          "native ASR batch keeps per-item inputs configs and order");
    check(output[0].token_ids[0] == 1 && output[1].token_ids[2] == 0,
          "native ASR batch executes once without single-transcribe fallback");
    check(output[1].segments.size() == 1 && output[1].segments[0].text == "batch_asr:fr!",
          "ASR batch shares owned text/segment storage");
    check(rejects([&] { (void)asr.run({{{{audio}, {}}, {{audio}, {{"suffix", false}}}}}); },
                  TRTMC_INVALID_CONFIG),
          "invalid ASR item rejects entire batch before execution");
    check(asr.run({{{{audio}, {}}}})[0].token_ids[0] == 2, "invalid ASR batch did not execute");

    const auto translation = model.task<trtmc::BatchSpeechTranslation>();
    auto translated =
        translation.run({{{{audio, std::string{"de"}, std::string{"fr"}}, {{"suffix", "?"}}},
                          {{audio, std::string{"en"}, std::string{"de"}}, {}}}});
    check(translated[0].text == "batch_translate:fr->de?" &&
              translated[1].text == "batch_translate:de->en!" && translated[1].token_ids[2] == 0,
          "native translation batch preserves independent language pairs");
    check(asr.run({{}}).empty() && translation.run({{}}).empty(),
          "empty batches retain distinct typed contracts");
}
void test_mixed(const std::string& path, const trtmc::LoadOptions& options,
                trtmc::AudioView audio) {
    const auto model = trtmc::Model::load(path, options);
    const auto mixed = model.task<trtmc::MixedBatchSpeechToText>();
    const trtmc::MixedBatchSpeechToTextRequest request{{
        {trtmc::SpeechTranscriptionRequest{audio, std::string{"en"}}, {{"suffix", "?"}}},
        {trtmc::SpeechTranslationRequest{audio, std::string{"de"}, std::string{"fr"}}, {}},
    }};
    auto output = mixed.run(request);
    check(output.size() == 2 && output[0].text == "mixed_asr:en?" &&
              output[1].text == "mixed_translate:fr->de!",
          "mixed native batch preserves per-item operation language and config");
    const auto counts = output[1].token_ids;
    check(counts[0] == 1 && counts[1] == 1 && counts[2] == 0 && counts[3] == 0 && counts[4] == 0 &&
              counts[5] == 0,
          "mixed native batch calls neither single nor homogeneous batch interfaces");
    auto invalid = request;
    invalid.items[1].config = trtmc::Config{{"suffix", false}};
    check(rejects([&] { (void)mixed.run(invalid); }, TRTMC_INVALID_CONFIG),
          "mixed batch prevalidates every variant before execution");
    check(mixed.run(request)[0].token_ids[0] == 2,
          "rejected mixed batch leaves execution state untouched");
    check(output[1].segments[0].text == "mixed_translate:fr->de!",
          "mixed batch preserves owned segment views");
    check(mixed.run({{}}).empty(), "empty mixed batch is representable");
}

void test_generated_batches(const std::string& path, const trtmc::LoadOptions& options) {
    const auto model = trtmc::Model::load(path, options);
    const auto audio = model.task<trtmc::BatchTextToAudio>();
    auto result = audio.run(
        {{{{"wind"}, {{"preset", "calm"}}}, {{"rain now"}, {{"gain", 0.5}, {"preset", "quiet"}}}}});
    check(result.size() == 2 && result[0].samples.size() == 4 && result[1].samples.size() == 10 &&
              result[0].channels == 1 && result[1].channels == 2 &&
              result[0].sample_rate == 24000 && result[1].sample_rate == 16000 &&
              result[1].frame_count() == 5,
          "native audio batch retains unequal actual PCM lengths, sample rates and channels");
    check(result[0].samples[0] == 0.04F && result[0].samples[1] == 0.04F &&
              result[1].samples[0] == 0.04F && result[1].samples[1] == 0.025F &&
              result[0].setup_ms == 1 && result[1].inference_ms == 0,
          "one family batch call receives item text/config without calling single generation");
    const auto speech = model.task<trtmc::BatchTextToSpeech>();
    auto spoken =
        speech.run({{{{"Hello", std::string{"en"}}, {{"speaker", 1}, {"normalize", false}}},
                     {{"Bonjour", std::string{"fr"}}, {}}}});
    check(spoken.size() == 2 && spoken[0].samples.size() == 4 && spoken[1].samples.size() == 10 &&
              spoken[0].samples[1] == 0.1F && spoken[0].samples[2] == 0.1F &&
              spoken[0].samples[3] == 0 && spoken[1].samples[1] == 0 &&
              spoken[1].samples[2] == 0.2F && spoken[1].samples[3] == 0.25F &&
              spoken[0].setup_ms == 1 && spoken[1].inference_ms == 0,
          "native speech batch preserves per-item language/speaker/normalization and family "
          "defaults");
    check(audio.config_fields().size() == 2 && speech.config_fields().size() == 3,
          "each synthesis batch has its own family-declared config metadata");
    const trtmc::BatchTextToAudioRequest good{{{{"a"}, {}}, {{"b"}, {}}}};
    const auto before = audio.run(good)[0].setup_ms;
    for (const auto& config : std::vector<trtmc::Config>{{{"missing", 1}},
                                                         {{"gain", "bad"}},
                                                         {{"gain", -1.0}},
                                                         {{"preset", "one"}, {"preset", "two"}}}) {
        check(rejects([&] { (void)audio.run({{{{"a"}, {}}, {{"b"}, config}}}); },
                      TRTMC_INVALID_CONFIG),
              "invalid later item rejects the whole synthesis batch during family preflight");
    }
    check(audio.run(good)[0].setup_ms == before + 1,
          "bad item configs do not start partial native execution");
    check(rejects([&] { (void)audio.run({{}}); }, TRTMC_INVALID_ARGUMENT) &&
              rejects([&] { (void)speech.run({{}}); }, TRTMC_INVALID_ARGUMENT),
          "new synthesis batch contracts reject empty submissions without changing ASR batches");
    check(
        rejects([&] { (void)speech.run({{{{"x", std::string{}}, {}}}}); }, TRTMC_INVALID_ARGUMENT),
        "explicit empty per-item speech language is not omission");
    auto zero = audio.run({{{{""}, {{"gain", 0.0}, {"preset", ""}}}}});
    check(zero[0].samples.size() == 4 && zero[0].samples[0] == 0 && zero[0].samples[3] == 0,
          "zero/empty config values remain explicit and trailing PCM zeros are not trimmed");
    auto moved = std::move(result);
    check(result.empty() && moved.size() == 2 && moved[1].sample_rate == 16000,
          "batch result move clears source count and preserves owned PCM");
    check(rejects([&] { (void)result.at(0); }, TRTMC_INVALID_ARGUMENT) &&
              rejects([&] { (void)moved.at(2); }, TRTMC_INVALID_ARGUMENT),
          "moved-from and out-of-range audio item views fail without stale owner access");
    auto assigned = audio.run(good);
    assigned = std::move(moved);
    check(moved.empty() && assigned[1].samples.size() == 10,
          "audio batch move assignment releases its former owner");
}

void test_generated_modes(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    for (const auto* mode :
         {"audio_single_only", "batch_audio_only", "batch_speech_only", "uniform_preset",
          "bad_generated_count", "bad_generated_metadata", "bad_generated_rate",
          "bad_generated_frame", "batch_execution_error", "empty_generated_item"})
        write_bundle(root / (std::string{"audio-generated-"} + mode + ".bundle"), mode);
    auto load = [&](const char* mode) {
        return trtmc::Model::load(
            (root / (std::string{"audio-generated-"} + mode + ".bundle")).string(), options);
    };
    const auto single = load("audio_single_only");
    check(single.supports<trtmc::TextToAudio>() && single.supports<trtmc::TextToSpeech>() &&
              !single.supports<trtmc::BatchTextToAudio>() &&
              !single.supports<trtmc::BatchTextToSpeech>(),
          "single synthesis does not advertise either native batch");
    const auto only_audio = load("batch_audio_only");
    check(only_audio.supports<trtmc::BatchTextToAudio>() &&
              !only_audio.supports<trtmc::TextToAudio>() &&
              !only_audio.supports<trtmc::BatchTextToSpeech>(),
          "batch-audio support is independent of single and speech contracts");
    const auto only_speech = load("batch_speech_only");
    check(only_speech.supports<trtmc::BatchTextToSpeech>() &&
              !only_speech.supports<trtmc::TextToSpeech>() &&
              !only_speech.supports<trtmc::BatchTextToAudio>(),
          "batch-speech has an independent loaded-model declaration");
    const auto uniform = load("uniform_preset").task<trtmc::BatchTextToAudio>();
    auto defaults = uniform.run({{{{"one"}, {}}, {{"two"}, {{"preset", ""}}}}});
    check(defaults.size() == 2 && defaults[0].setup_ms == 1,
          "omitted preset and explicit equivalent default remain compatible");
    check(rejects([&] { (void)uniform.run({{{{"one"}, {{"preset", "calm"}}}, {{"two"}, {}}}}); },
                  TRTMC_INVALID_CONFIG),
          "family rejects incompatible native-batch voices after default resolution");
    auto same = uniform.run({{{{"one"}, {{"preset", "calm"}}}, {{"two"}, {{"preset", "calm"}}}}});
    check(same[0].setup_ms == 2 && defaults[1].samples[1] == 0,
          "uniformity preflight precedes execution and leaves earlier result storage intact");
    const trtmc::BatchTextToAudioRequest request{{{{"one"}, {}}, {{"two"}, {}}}};
    for (const auto* mode : {"bad_generated_count", "bad_generated_metadata", "bad_generated_rate",
                             "bad_generated_frame", "batch_execution_error"}) {
        const auto model = load(mode);
        check(
            rejects([&] { (void)model.task<trtmc::BatchTextToAudio>().run(request); },
                    TRTMC_INTERNAL_ERROR),
            "wrong result count, malformed PCM or execution failure cannot return partial success");
        check(rejects(
                  [&] {
                      (void)model.task<trtmc::BatchTextToSpeech>().run(
                          {{{{"one"}, {}}, {{"two"}, {}}}});
                  },
                  TRTMC_INTERNAL_ERROR),
              "speech synthesis batch uses the same all-or-error result contract");
    }
    auto empty_item = load("empty_generated_item").task<trtmc::BatchTextToAudio>().run(request);
    check(empty_item.size() == 2 && empty_item[1].samples.empty() && empty_item[1].channels == 2 &&
              empty_item[1].sample_rate == 16000,
          "a family-declared valid empty waveform is not confused with a failed batch");
    auto retained = [&] {
        auto model = load("batch_speech_only");
        trtmc::BatchTextToSpeechRequest input{
            {{{"owned", std::string{"fr"}}, {{"normalize", false}}}}};
        return model.task<trtmc::BatchTextToSpeech>().run(input);
    }();
    check(retained[0].samples[0] == 0.05F && retained[0].samples[2] == 0.2F &&
              retained[0].samples[3] == 0,
          "PCM survives temporary model/proxy/input/config destruction");
    for (const auto* mode :
         {"audio_single_only", "batch_audio_only", "batch_speech_only", "uniform_preset",
          "bad_generated_count", "bad_generated_metadata", "bad_generated_rate",
          "bad_generated_frame", "batch_execution_error", "empty_generated_item"})
        std::filesystem::remove(root / (std::string{"audio-generated-"} + mode + ".bundle"));
}
} // namespace

void test_frame_features(const std::filesystem::path& root) {
    using namespace trtmc;
    const auto path = root / "audio-frame-features.bundle";
    write_bundle(path, "frame_features");
    LoadOptions options;
    options.runtime_root = root.string();
    auto model = Model::load(path.string(), options);
    auto task = model.task<AudioToFrameFeatures>();
    float samples[]{.5F, 1, -1, .25F};
    AudioToFrameFeaturesRequest request{{{samples, 4}, 44100, 2}};
    auto result = task.run(request);
    check(result.features().rows == 2 && result.features().columns == 3 &&
              result.features().values[0] == 1.5F && result.features().values[1] == 2 &&
              result.features().values[2] == .25F,
          "frame features preserve interleaved PCM and channels through the C ABI");
    check(result.sample_rate() == 44100 && result.frame_stride_samples() == 80 &&
              result.first_frame_center_samples() == 39.5,
          "frame features retain the family timing grid without resampling");
    auto bad = request;
    bad.audio.channels = 0;
    check(rejects([&] { (void)task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "zero frame-feature channels rejected");
    bad = request;
    bad.audio.samples = {samples, 3};
    check(rejects([&] { (void)task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "incomplete PCM frames rejected");
    bad = request;
    bad.audio.sample_rate = 0;
    check(rejects([&] { (void)task.run(bad); }, TRTMC_INVALID_ARGUMENT),
          "invalid explicit rate rejected");
    check(rejects([&] { (void)task.run(request, {{"unknown", 1}}); }, TRTMC_INVALID_CONFIG),
          "undeclared feature config rejected");
    request.audio.sample_rate = std::nullopt;
    auto next = task.run(request);
    check(next.features().values[0] == 2.5F && next.sample_rate() == 16000,
          "invalid requests do not enter provider and absent input rate reaches family");
    samples[0] = 99;
    check(result.features().values[0] == 1.5F,
          "feature result snapshot survives input mutation and later run");
    auto retained = Model::load(path.string(), options).task<AudioToFrameFeatures>().run(request);
    check(retained.features().values[0] == 100,
          "feature result retains storage after public owners release");
    for (const auto* mode : {"frame_features_bad_shape", "frame_features_bad_grid",
                             "frame_features_bad_rate", "frame_features_nonfinite"}) {
        write_bundle(path, mode);
        auto malformed = Model::load(path.string(), options).task<AudioToFrameFeatures>();
        check(rejects([&] { (void)malformed.run(request); }, TRTMC_INTERNAL_ERROR),
              "malformed family feature matrices and timing cannot escape C ABI");
    }
    std::filesystem::remove(path);
}
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    const std::filesystem::path root(argv[1]);
    test_frame_features(root);
    const auto full = root / "audio-full.bundle";
    const auto restricted = root / "audio-asr.bundle";
    const auto explicit_language = root / "audio-explicit.bundle";
    const auto bad_audio = root / "audio-bad-pcm.bundle";
    const auto bad_labels = root / "audio-bad-labels.bundle";
    const auto explicit_rate = root / "audio-explicit-rate.bundle";
    write_bundle(full, "audio_all");
    write_bundle(restricted, "asr_only");
    write_bundle(explicit_language, "explicit_languages");
    write_bundle(bad_audio, "bad_audio");
    write_bundle(bad_labels, "bad_labels");
    write_bundle(explicit_rate, "explicit_sample_rate");
    trtmc::LoadOptions options;
    options.runtime_root = root.string();
    const float pcm[] = {0.1F, 0.2F, 0.3F, 0.4F};
    const trtmc::AudioView audio{{pcm, 4}, 16000, 2};
    const auto model = trtmc::Model::load(full.string(), options);
    test_stateless(model, audio);
    test_spectrogram(root, options);
    test_audio_to_audio(root, options);
    check(!model.supports<trtmc::AudioToAudio>(),
          "a family without an advertised PCM conversion Task does not expose it");
    check(!model.supports<trtmc::SpectrogramToAudio>(),
          "a family without an advertised spectrogram Task does not expose it");
    test_history(full.string(), options);
    test_history_batch(full.string(), options, root);
    test_batches(full.string(), options, audio);
    test_mixed(full.string(), options, audio);
    test_generated_batches(full.string(), options);
    test_generated_modes(root, options);
    test_codec(root, options);
    test_codec_packets(root, options);
    test_timed_label_modes(root, options, audio);
    const auto limited = trtmc::Model::load(restricted.string(), options);
    check(limited.supports<trtmc::SpeechTranscription>() &&
              !limited.supports<trtmc::SpeechTranslation>() &&
              !limited.supports<trtmc::BatchSpeechTranscription>(),
          "loaded mode limits supported audio contracts");
    check(!limited.supports<trtmc::MixedBatchSpeechToText>(),
          "single ASR does not imply mixed native batch support");
    const auto explicit_model = trtmc::Model::load(explicit_language.string(), options);
    check(rejects([&] { (void)explicit_model.task<trtmc::TextToSpeech>().run({"Hello"}); },
                  TRTMC_INVALID_ARGUMENT),
          "family with no synthesis language default rejects omission");
    check(rejects([&] { (void)explicit_model.task<trtmc::SpeechTranslation>().run({audio}); },
                  TRTMC_INVALID_ARGUMENT),
          "family with no translation target default rejects omission");
    const auto rate_model = trtmc::Model::load(explicit_rate.string(), options);
    auto unspecified = audio;
    unspecified.sample_rate.reset();
    check(rejects([&] { (void)rate_model.task<trtmc::SpeechTranscription>().run({unspecified}); },
                  TRTMC_INVALID_ARGUMENT),
          "family without input-rate default rejects omission");
    check(rate_model.task<trtmc::SpeechTranscription>().run({audio}).token_ids()[1] == 16000,
          "same family accepts a known explicit rate");
    check(rejects(
              [&] {
                  (void)trtmc::Model::load(bad_audio.string(), options)
                      .task<trtmc::TextToAudio>()
                      .run({"wind"});
              },
              TRTMC_INTERNAL_ERROR),
          "invalid family output channel metadata rejected");
    check(rejects(
              [&] {
                  (void)trtmc::Model::load(bad_labels.string(), options)
                      .task<trtmc::AudioLanguageIdentification>()
                      .run({audio});
              },
              TRTMC_INTERNAL_ERROR),
          "language identification cannot return unlabeled ordinal scores");
    check(rejects(
              [&] {
                  (void)trtmc::Model::load(bad_labels.string(), options)
                      .task<trtmc::AudioToClassScores>()
                      .run({audio});
              },
              TRTMC_INTERNAL_ERROR),
          "audio class scores without a vocabulary cannot leave a class unnamed");
    auto retained = [&] {
        const auto temporary = trtmc::Model::load(full.string(), options);
        return temporary.task<trtmc::TextToAudio>().run({"wind"});
    }();
    check(retained.samples()[0] == 0.04F, "audio result survives temporary model/proxy owners");
    for (const auto& file :
         {full, restricted, explicit_language, bad_audio, bad_labels, explicit_rate})
        std::filesystem::remove(file);
    std::cerr << (failures == 0 ? "ALL PASSED\n" : "SOME FAILED\n");
    return failures;
}
