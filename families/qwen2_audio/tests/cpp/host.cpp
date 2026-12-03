/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qwen2_audio/runtime/prompt.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

using namespace trtmc;
using namespace trtmc::internal;
using namespace trtmc::qwen2_audio;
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
        require(tokenizer->decode(ids) == test.at("decoded"),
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
    config.audio_token_id = tokenizer->id_for_token("<|AUDIO|>");

    std::vector<float> pcm(321);
    pcm[160] = 0.25F;
    const AudioView clip{{pcm.data(), pcm.size()}, 16000, 1};
    const AudioTextPart parts[]{clip, TextPartView{"abab"}};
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
