/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int verify_transcription_c(const char*, const char*, trtmc_audio_view_v1, int64_t,
                                      trtmc_i32_view, trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            return 1;
        std::ifstream pcm(argv[3], std::ios::binary | std::ios::ate);
        const auto bytes = pcm.tellg();
        if (!pcm || bytes <= 0 || bytes % sizeof(float))
            return 1;
        std::vector<float> samples(static_cast<std::size_t>(bytes) / sizeof(float));
        pcm.seekg(0);
        if (!pcm.read(reinterpret_cast<char*>(samples.data()), bytes))
            return 1;
        const auto rate = static_cast<std::uint32_t>(std::stoul(argv[4]));
        const auto limit = static_cast<std::int64_t>(std::stoll(argv[5]));
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        if (model.supports<trtmc::SpeechTranslation>())
            return 1;
        auto task = model.task<trtmc::SpeechTranscription>();
        const trtmc::AudioView audio{{samples.data(), samples.size()}, rate, 1};
        try {
            (void)task.run({audio, std::nullopt}, {{"max_output_tokens", std::int64_t{0}}});
            return 1;
        } catch (const trtmc::Error& error) {
            if (error.code() != TRTMC_INVALID_CONFIG)
                throw;
        }
        const auto result = task.run({audio, std::nullopt}, {{"max_output_tokens", limit}});
        const auto ids = result.token_ids();
        const auto text = result.text();
        if (!verify_transcription_c(argv[1], argv[2], {samples.data(), samples.size(), 1, rate, 1},
                                    limit, {ids.data(), ids.size()}, {text.data(), text.size()}))
            return 1;
        std::cout << nlohmann::json({{"text", text},
                                     {"token_ids", std::vector<int32_t>(ids.begin(), ids.end())}})
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
