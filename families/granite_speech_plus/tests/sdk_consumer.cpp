/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" int verify_transcription_c(const char*, const char*, trtmc_audio_view_v1, int64_t,
                                      trtmc_i32_view, trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            return 1;
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::SpeechTranscription>();
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto results = nlohmann::json::array();
        std::vector<float> first;
        for (const auto& r : requests) {
            std::vector<float> samples(66560);
            std::ifstream f(r.at("file").get<std::string>(), std::ios::binary);
            f.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float));
            if (!f)
                return 1;
            if (first.empty())
                first = samples;
            const auto limit = r.at("max_output_tokens").get<std::int64_t>();
            const trtmc::SpeechTranscriptionRequest request{
                {{samples.data(), samples.size()}, 16000, 1}, "en"};
            const auto result = task.run(request, {{"max_output_tokens", limit}});
            const auto ids = result.token_ids();
            const auto text = result.text();
            if (!verify_transcription_c(argv[1], argv[2],
                                        {samples.data(), samples.size(), 1, 16000, 1}, limit,
                                        {ids.data(), ids.size()}, {text.data(), text.size()}))
                throw std::runtime_error("granite_speech_plus C11 output mismatch");
            results.push_back({{"text", std::string(text)},
                               {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())}});
        }
        for (int mode = 0; mode < 13; ++mode) {
            auto samples = first;
            const auto limit = requests.at(0).at("max_output_tokens").get<std::int64_t>();
            trtmc::SpeechTranscriptionRequest request{
                {{mode == 0 ? nullptr : samples.data(), mode == 1 ? 66559U : samples.size()},
                 mode == 4 ? 8000U : 16000U,
                 1},
                mode == 8 ? "de" : "en"};
            trtmc::Config config{{"max_output_tokens", mode == 5 ? 0 : mode == 6 ? 129 : limit}};
            if (mode == 2)
                samples[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                samples[0] = 1.01F;
            if (mode == 7)
                config.add("beam_size", std::int64_t{2});
            if (mode == 9)
                config.add("target_language", "de");
            if (mode == 10)
                config.add("timestamps", true);
            if (mode == 12)
                config.add("punctuation", false);
            bool rejected = false;
            try {
                if (mode == 11)
                    (void)model.task<trtmc::SpeechTranslation>();
                else
                    (void)task.run(request, config);
            } catch (const trtmc::Error& e) {
                rejected = e.code() == TRTMC_INVALID_ARGUMENT || e.code() == TRTMC_INVALID_CONFIG ||
                           e.code() == TRTMC_UNSUPPORTED;
            }
            if (!rejected)
                throw std::runtime_error("granite_speech_plus invalid request accepted");
            const auto recovered = task.run({{{first.data(), first.size()}, 16000, 1}, "en"},
                                            {{"max_output_tokens", limit}});
            const auto ids = recovered.token_ids();
            if (recovered.text() != results.at(0).at("text").get<std::string>() ||
                std::vector<int32_t>(ids.begin(), ids.end()) !=
                    results.at(0).at("token_ids").get<std::vector<int32_t>>())
                throw std::runtime_error("granite_speech_plus state leaked");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
