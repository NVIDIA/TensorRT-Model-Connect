/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicflamingo/runtime/prompt.h"
#include "families/musicflamingo/runtime/wav.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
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
        rejects([&] { load_tokenizer(unsupported); }, field);
    };
    check_layout("normalizer", nullptr);
    check_layout("normalizer", {{"type", "Sequence"}, {"normalizers", Json::array()}});
    check_layout("pre_tokenizer", {{"type", "Metaspace"}});
    check_layout("decoder", {{"type", "Metaspace"}});
    check_layout("post_processor", {{"type", "TemplateProcessing"}});
    bad = layout;
    bad["model"]["fuse_unk"] = true;
    rejects([&] { load_tokenizer(bad); }, "accepted an unsupported fuse_unk setting");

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
    invalid[16] = static_cast<char>(0x7F);
    std::istringstream bad(invalid);
    rejects([&] { read_pcm16_wav(bad); }, "accepted a chunk larger than its RIFF bounds");
    std::istringstream truncated(bytes.substr(0, bytes.size() - 1));
    rejects([&] { read_pcm16_wav(truncated); }, "accepted a truncated WAV");
}

void fft_lengths() {
    FrontendConfig config;
    validate_frontend(config, std::vector<float>(201 * config.num_mel_bins));
    config.n_fft = 14;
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
