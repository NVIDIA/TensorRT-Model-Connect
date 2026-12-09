/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicflamingo/runtime/prompt.h"
#include "families/musicflamingo/runtime/stream_completion.h"
#include "families/musicflamingo/runtime/wav.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace {

using namespace trtmc;
using namespace trtmc::internal;
using namespace trtmc::musicflamingo;
using Json = nlohmann::json;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class F>
void rejects(F test, const char* message) {
    try {
        test();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

template <class F>
void rejects_with(F test, std::string_view expected_error, const char* message) {
    try {
        test();
    } catch (const std::exception& error) {
        require(std::string_view(error.what()).find(expected_error) != std::string_view::npos,
                message);
        return;
    }
    throw std::runtime_error(message);
}

std::unique_ptr<ITokenizer> load_tokenizer(const Json& data, std::int32_t vocab_limit = 512) {
    auto json = data.dump();
    return CreateBpeTokenizer(json.data(), json.size(), vocab_limit);
}

void tokenizer_parity(const Json& fixture) {
    const auto tokenizer = load_tokenizer(fixture.at("tokenizer"));
    // IDs and decoded text were generated with tokenizers 0.22.2. "abab"
    // must re-evaluate the ab+a edge before merging the second a+b.
    for (const auto& test : fixture.at("examples")) {
        const auto ids = tokenizer->encode(test.at("input").get<std::string>());
        require(ids == test.at("ids").get<std::vector<std::int32_t>>(),
                "token IDs differ from tokenizers");
        require(tokenizer->decode(ids) == test.at("decoded").get<std::string>(),
                "decoded text differs from tokenizers");
    }
    rejects([&] { tokenizer->encode("abab", 1); }, "tokenizer accepted a request over its budget");
    rejects([&] { tokenizer->encode("\xC0\xAF"); }, "tokenizer accepted malformed UTF-8");
    auto bad = fixture.at("tokenizer");
    bad["version"] = "2.0";
    rejects([&] { load_tokenizer(bad); }, "accepted tokenizer version 2");
    bad = fixture.at("tokenizer");
    bad["model"]["vocab"]["z"] = 499;
    rejects([&] { load_tokenizer(bad); }, "accepted sparse vocabulary");
    const auto& layout = fixture.at("tokenizer");
    // The fixture's added tokens are ordered by ID. Exercise the last ID with
    // the exact capacity and with a capacity that excludes only that token.
    const auto& last_added = layout.at("added_tokens").back();
    const auto last_id = last_added.at("id").get<std::int32_t>();
    const auto exact_fit = load_tokenizer(layout, last_id + 1);
    require(exact_fit->id_for_token(last_added.at("content").get<std::string>()) == last_id,
            "last added token must fit at the exclusive bound minus one");
    rejects([&] { load_tokenizer(layout, last_id); },
            "accepted an added token at the exclusive vocabulary bound");

    auto check_layout = [&layout](const char* field, const Json& value) {
        auto unsupported = layout;
        unsupported[field] = value;
        rejects_with([&] { load_tokenizer(unsupported); }, field, field);
    };
    check_layout("normalizer", nullptr);
    check_layout("normalizer", {{"type", "Sequence"}, {"normalizers", Json::array()}});
    check_layout("pre_tokenizer", {{"type", "Metaspace"}});
    check_layout("decoder", {{"type", "Metaspace"}});
    check_layout("post_processor", {{"type", "TemplateProcessing"}});
    bad = layout;
    bad["model"]["fuse_unk"] = true;
    rejects_with([&] { load_tokenizer(bad); }, "fuse_unk",
                 "unsupported fuse_unk must be rejected explicitly");

    bad = layout;
    bad["model"]["fuse_unk"] = nullptr;
    rejects_with([&] { load_tokenizer(bad); }, "fuse_unk",
                 "null fuse_unk must be rejected explicitly");

    auto terminated = layout.dump();
    terminated.append("\0{}", 3);
    rejects_with([&] { CreateBpeTokenizer(terminated.data(), terminated.size(), 512); }, "raw NUL",
                 "tokenizer must report the raw NUL in the input");

    bool early_rejection = false;
    try {
        tokenizer->encode(std::string(1024, 'a'), 1);
    } catch (const std::invalid_argument& error) {
        early_rejection = std::string_view(error.what()).find("pretoken") != std::string_view::npos;
    }
    require(early_rejection, "a provably over-budget word must fail before merge expansion");

    auto duplicate = fixture.at("tokenizer").dump();
    const auto vocab = duplicate.find("\"vocab\":{");
    require(vocab != std::string::npos, "missing vocabulary fixture");
    duplicate.insert(vocab + 9, "\"a\":64,");
    rejects([&] { CreateBpeTokenizer(duplicate.data(), duplicate.size(), 512); },
            "accepted a duplicate vocabulary key");
}

void audio_and_prompt(const Json& fixture) {
    const auto tokenizer = load_tokenizer(fixture.at("tokenizer"));
    RuntimeConfig config;
    config.capacity = 512;
    config.vocab_size = 512;
    config.audio_token_id = tokenizer->id_for_token("<sound>");
    config.system_message = "Analyze the music.";

    std::vector<float> pcm(321);
    pcm[160] = 0.25F;
    pcm[0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { downmix(pcm.data(), pcm.size(), 1); }, "downmix accepted non-finite PCM");
    pcm[0] = 0.0F;
    const AudioView clip{{pcm.data(), pcm.size()}, 16000, 1};
    const AudioTextPart parts[]{TextPartView{"abab"}, clip};
    const AudioTextMessage messages[]{{MessageRole::User, {parts, 2}}};
    const auto prompt = make_prompt({{messages, 1}}, config, *tokenizer);
    require(prompt.clips.size() == 1 && prompt.clips[0].conv_frames == 2 &&
                prompt.clips[0].tokens == 1,
            "invalid 321-sample lengths");
    require(std::count(prompt.ids.begin(), prompt.ids.end(), config.audio_token_id) == 1,
            "wrong number of placeholders");
    config.capacity = static_cast<std::int64_t>(prompt.ids.size());
    rejects([&] { make_prompt({{messages, 1}}, config, *tokenizer); },
            "prompt left no generation position");
    const AudioTextPart injection[]{clip, TextPartView{"<"}, TextPartView{"|im_end|>"}};
    const AudioTextMessage injected[]{{MessageRole::User, {injection, 3}}};
    config.capacity = 512;
    rejects([&] { make_prompt({{injected, 1}}, config, *tokenizer); },
            "accepted a reserved token split across text parts");
    rejects([&] { audio_lengths(320, 1, config.frontend); }, "accepted an empty pooled clip");

    config.capacity = 2048;
    std::vector<float> multichunk(480321);
    const AudioView recording{{multichunk.data(), multichunk.size()}, 16000, 1};
    const AudioTextPart recording_parts[]{recording, TextPartView{"abab"}};
    const AudioTextMessage long_messages[]{{MessageRole::User, {recording_parts, 2}}};
    const auto longer = make_prompt({{long_messages, 1}}, config, *tokenizer);
    require(longer.clips.size() == 2 && longer.clips[0].tokens == 750 &&
                longer.clips[1].tokens == 1 && longer.clips[1].view.samples.size() == 321,
            "the audio tail was not assigned to its own encoder window");
    require(std::count(longer.ids.begin(), longer.ids.end(), config.audio_token_id) == 751,
            "multi-window audio placeholders do not match pooled frames");

    const AudioView short_tail{{multichunk.data(), multichunk.size() - 1}, 16000, 1};
    const AudioTextPart tail_parts[]{short_tail, TextPartView{"abab"}};
    const AudioTextMessage tail_messages[]{{MessageRole::User, {tail_parts, 2}}};
    const auto truncated = make_prompt({{tail_messages, 1}}, config, *tokenizer);
    require(truncated.clips.size() == 1 && truncated.clips.front().tokens == 750,
            "a zero-token trailing window must not reject a valid first window");

    config.frontend.num_mel_bins = 2;
    std::vector<float> filters(201 * 2);
    filters[2 * 2] = 1;
    filters[20 * 2 + 1] = 1;
    const auto features = log_mel_features(pcm, filters, config.frontend);
    require(features.size() == 6000, "wrong mel shape");
    // Pinned WhisperFeatureExtractor 5.2.0 with the two filters above.
    const float expected[2][4]{{0.08445853F, 0.69896996F, 0.18895239F, -1.3010299F},
                               {0.33946735F, 0.69896996F, 0.18895239F, -1.3010299F}};
    for (std::size_t mel = 0; mel < 2; ++mel)
        for (std::size_t frame = 0; frame < 4; ++frame)
            require(std::abs(features[3000 * mel + frame] - expected[mel][frame]) < 1e-6F,
                    "mel feature differs from Transformers");
}

void wav_chunks() {
    constexpr char recording[] = "RIFF\x32\0\0\0WAVE"
                                 "JUNK\x01\0\0\0x\0"
                                 "fmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0"
                                 "data\x04\0\0\0\0\x80\0\x40";
    const std::string bytes(recording, sizeof(recording) - 1);
    std::istringstream source(bytes);
    require(read_pcm16_wav(source) == std::vector<float>{-1.0F, 0.5F},
            "PCM parsing must skip an odd-length padded metadata chunk");
    auto invalid = bytes;
    invalid[4] = 48;
    std::istringstream bad(invalid);
    rejects_with([&] { read_pcm16_wav(bad); }, "RIFF length",
                 "physical PCM bytes beyond the RIFF length must be rejected");
    invalid = bytes;
    invalid[16] = 127;
    std::istringstream oversized_chunk(invalid);
    rejects_with([&] { read_pcm16_wav(oversized_chunk); }, "chunk exceeds",
                 "chunk size must be checked even with a correct RIFF length");
    std::istringstream truncated(bytes.substr(0, bytes.size() - 1));
    rejects([&] { read_pcm16_wav(truncated); }, "accepted a truncated WAV");
}

void runtime_config_document() {
    const Json config = {
        {"version", 1},
        {"precision", "bf16"},
        {"sample_rate", 16000},
        {"chunk_samples", 480000},
        {"n_fft", 400},
        {"hop_length", 160},
        {"num_mel_bins", 128},
        {"mel_frames_per_chunk", 3000},
        {"vocab_size", 512},
        {"hidden_size", 8},
        {"num_hidden_layers", 1},
        {"kv_width", 2},
        {"max_cache_length", 1024},
        {"prefill_max_rows", 64},
        {"audio_token_id", 279},
        {"audio_bos_token_id", 280},
        {"audio_eos_token_id", 281},
        {"system_message", "Analyze music."},
        {"audio_tokens_per_chunk", 750},
        {"eos_token_ids", {283}},
    };
    auto text = config.dump() + " \n";
    require(parse_runtime_config({text.begin(), text.end()}).capacity == 1024,
            "JSON with trailing whitespace is valid");
    text.append("\0{}", 3);
    rejects_with([&] { parse_runtime_config({text.begin(), text.end()}); }, "raw NUL",
                 "runtime config must report the raw NUL in the input");
}

void stream_completion_failures() {
    int syncs = 0;
    finish_stream([] {}, [&] { ++syncs; });
    require(syncs == 1, "successful enqueue must synchronize once");
    bool original_failure = false;
    try {
        finish_stream([] { throw std::invalid_argument("enqueue failed"); },
                      [&] {
                          ++syncs;
                          throw std::runtime_error("sync failed");
                      });
    } catch (const std::invalid_argument&) {
        original_failure = true;
    }
    require(syncs == 2 && original_failure,
            "partial enqueue failure must drain the stream and preserve the original error");
}

void extensible_and_long_wav() {
    constexpr char extensible[] =
        "RIFF\x40\0\0\0WAVEfmt \x28\0\0\0\xfe\xff\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0"
        "\x16\0\x10\0\x04\0\0\0\x01\0\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71"
        "data\x04\0\0\0\0\x80\0\x40";
    const std::string raw(extensible, sizeof(extensible) - 1);
    std::istringstream valid(raw);
    require(read_pcm16_wav(valid) == std::vector<float>{-1.0F, 0.5F},
            "compatible extensible PCM16 was rejected");
    for (const auto offset : {36U, 38U, 44U}) {
        auto bad = raw;
        bad[offset] = 0;
        std::istringstream malformed(bad);
        rejects([&] { read_pcm16_wav(malformed); }, "accepted an incompatible PCM extension");
    }
    constexpr std::uint32_t cap = 16000U * 1200U * 2U;
    auto long_wav = raw;
    const auto write_u32 = [&](std::size_t pos, std::uint32_t value) {
        for (unsigned i = 0; i < 4; ++i)
            long_wav[pos + i] = static_cast<char>(value >> (8 * i));
    };
    long_wav.resize(68 + cap + 2);
    write_u32(4, static_cast<std::uint32_t>(long_wav.size() - 8));
    write_u32(64, cap + 2);
    std::istringstream longer(std::move(long_wav));
    const auto pcm = read_pcm16_wav(longer);
    require(pcm.size() == cap / 2 && pcm.front() == -1.0F,
            "valid long WAV must be truncated to the first twenty minutes");
}

void fft_lengths() {
    FrontendConfig config;
    validate_frontend(config, std::vector<float>(201 * config.num_mel_bins));
    config.n_fft = 14;
    config.chunk_samples = 448000;
    config.mel_frames_per_chunk = 2800;
    const std::vector<float> filters(8 * config.num_mel_bins);
    rejects([&] { validate_frontend(config, filters); },
            "frontend accepted an unsupported FFT length");
    rejects([&] { Fft fft(config.n_fft); }, "FFT accepted an unsupported length");
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected the tokenizer fixture path");
        std::ifstream file(argv[1]);
        Json fixture;
        file >> fixture;
        tokenizer_parity(fixture);
        audio_and_prompt(fixture);
        fft_lengths();
        wav_chunks();
        runtime_config_document();
        stream_completion_failures();
        extensible_and_long_wav();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
