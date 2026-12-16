/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/audio.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" int verify_c_transcript(const char*, const char*, trtmc_audio_view_v1, trtmc_string_view,
                                   std::int64_t, trtmc_i32_view, trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_fun_asr_nano_sdk_cpp BUNDLE RUNTIME REQUESTS");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::SpeechTranscription>();
        if (model.tasks().size() != 1 || model.supports<trtmc::SpeechTranslation>())
            throw std::runtime_error("FunASR must bind transcription only");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        nlohmann::json results = nlohmann::json::array();
        std::vector<float> first;
        std::string first_language;
        std::int64_t first_limit = 0;
        for (const auto& input : requests) {
            const int count = input.at("samples");
            if (count < 400 || count > 64000)
                throw std::invalid_argument("invalid PCM fixture size");
            std::vector<float> audio(count);
            std::ifstream source(input.at("file").get<std::string>(), std::ios::binary);
            source.read(reinterpret_cast<char*>(audio.data()), audio.size() * sizeof(float));
            if (!source)
                throw std::runtime_error("cannot read PCM fixture");
            const auto limit = input.at("max_new_tokens").get<std::int64_t>();
            auto language = input.at("language").get<std::string>();
            if (language.empty())
                language = "auto";
            const trtmc::SpeechTranscriptionRequest request{
                {{audio.data(), audio.size()}, 16000, 1}, language};
            const auto result = task.run(request, {{"max_output_tokens", limit}});
            const auto ids = result.token_ids();
            const auto text = result.text();
            if (results.empty()) {
                first = audio;
                first_language = language;
                first_limit = limit;
                if (!verify_c_transcript(argv[1], argv[2],
                                         {audio.data(), audio.size(), 1, 16000, 1},
                                         {language.data(), language.size()}, limit,
                                         {ids.data(), ids.size()}, {text.data(), text.size()}))
                    throw std::runtime_error("FunASR C11 and C++17 clients disagree");
            }
            results.push_back({{"text", std::string(text)},
                               {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}});
        }
        for (int mode = 0; mode < 15; ++mode) {
            auto samples = first;
            if (mode == 2)
                samples.resize(64001);
            trtmc::SpeechTranscriptionRequest request{{{samples.data(), samples.size()}, 16000, 1},
                                                      first_language};
            trtmc::Config config;
            config.add("max_output_tokens", mode == 5   ? std::int64_t{0}
                                            : mode == 6 ? std::int64_t{225}
                                                        : first_limit);
            switch (mode) {
            case 0:
                request.audio.samples = {nullptr, samples.size()};
                break;
            case 1:
                request.audio.samples = {samples.data(), 399};
                break;
            case 3:
                request.audio.sample_rate = 44100;
                break;
            case 4:
                request.source_language = "de";
                break;
            case 7:
                config.add("beam_size", std::int64_t{2});
                break;
            case 8:
                config.add("timestamps", true);
                break;
            case 9:
                config.add("task", std::string("translate"));
                break;
            case 10:
                samples[0] = std::numeric_limits<float>::quiet_NaN();
                break;
            case 11:
                config.add("punctuation", false);
                break;
            case 12:
                config.add("target_language", std::string("de"));
                break;
            case 13:
                config.add("lcs_merge", true);
                break;
            case 14:
                request.audio.channels = 2;
                break;
            }
            try {
                (void)task.run(request, config);
                throw std::runtime_error("FunASR accepted invalid PCM or transcription settings");
            } catch (const trtmc::Error& error) {
                if (error.code() != TRTMC_INVALID_ARGUMENT && error.code() != TRTMC_INVALID_CONFIG)
                    throw;
            }
            const auto recovered =
                task.run({{{first.data(), first.size()}, 16000, 1}, first_language},
                         {{"max_output_tokens", first_limit}});
            const auto ids = recovered.token_ids();
            if (std::vector<std::int32_t>(ids.begin(), ids.end()) !=
                    results.front().at("token_ids").get<std::vector<std::int32_t>>() ||
                recovered.text() != results.front().at("text").get<std::string>())
                throw std::runtime_error("FunASR state leaked after rejection");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
