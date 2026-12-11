/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_check.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: magpie_speech_sdk c11|cpp17 BUNDLE RUNTIME FIXTURE");
        std::ifstream file(argv[4]);
        const auto row = nlohmann::json::parse(file);
        const auto prompt = row.at("prompt").get<std::string>();
        const auto budget = row.at("max_new_tokens").get<int64_t>(),
                   seed = row.at("seed").get<int64_t>();
        const int chunks = row.value("chunk_frames", 0);
        std::ifstream pcm(row.at("pcm").get<std::string>(), std::ios::binary | std::ios::ate);
        const auto bytes = pcm.tellg();
        if (bytes <= 0 || bytes > 64 * 1024 * 1024 ||
            static_cast<std::streamoff>(bytes) % sizeof(float))
            throw std::runtime_error("invalid PCM fixture size");
        std::vector<float> expected(static_cast<size_t>(bytes) / sizeof(float));
        pcm.seekg(0);
        if (!pcm.read(reinterpret_cast<char*>(expected.data()), bytes))
            throw std::runtime_error("invalid PCM fixture");
        if (std::string_view(argv[1]) == "c11") {
            if (!magpie_check_c(argv[2], argv[3], prompt.c_str(), budget, seed, chunks,
                                expected.data(), expected.size()))
                throw std::runtime_error("C11 speech differs from checkpoint-tested PCM");
            return 0;
        }
        if (std::string_view(argv[1]) != "cpp17")
            throw std::invalid_argument("unknown public client");
        trtmc::LoadOptions load;
        load.runtime_root = argv[3];
        const auto model = trtmc::Model::load(argv[2], load);
        if (!model.supports<trtmc::TextToSpeech>() ||
            !model.supports<trtmc::StreamingTextToSpeech>())
            throw std::runtime_error("missing Magpie speech task");
        const trtmc::TextToSpeechRequest request{prompt, "en"};
        trtmc::Config cfg{{"max_new_tokens", budget}, {"seed", seed}};
        if (!chunks) {
            auto result = model.task<trtmc::TextToSpeech>().run(request, cfg);
            auto samples = result.samples();
            if (result.sample_rate() != 22050 || result.channels() != 1 ||
                !std::equal(samples.begin(), samples.end(), expected.begin(), expected.end()))
                throw std::runtime_error(
                    "C++17 complete speech differs from checkpoint-tested PCM");
        } else {
            cfg.add("chunk_frames", static_cast<int64_t>(chunks));
            auto task = model.task<trtmc::StreamingTextToSpeech>();
            const char* rank = std::getenv("OMPI_COMM_WORLD_RANK");
            const bool stop_here = !rank || std::string_view(rank) == "0";
            auto stopped =
                task.run(request, [=](const trtmc::AudioView&) { return !stop_here; }, cfg);
            const auto outcome = stop_here ? trtmc::AudioDeliveryOutcome::Stopped
                                           : trtmc::AudioDeliveryOutcome::Complete;
            if (stopped.outcome != outcome || !stopped.emitted_sample_count)
                throw std::runtime_error("stream did not honor the rank's callback outcome");
            size_t count = 0;
            auto complete = task.run(
                request,
                [&](const trtmc::AudioView& chunk) {
                    if (chunk.sample_rate != 22050 || chunk.channels != 1 ||
                        chunk.samples.size() > expected.size() - count ||
                        !std::equal(chunk.samples.begin(), chunk.samples.end(),
                                    expected.begin() + count))
                        throw std::runtime_error("C++17 stream differs from checkpoint-tested PCM");
                    count += chunk.samples.size();
                    return true;
                },
                cfg);
            if (complete.emitted_sample_count != count || complete.emitted_frame_count != count ||
                count != expected.size() ||
                complete.outcome != trtmc::AudioDeliveryOutcome::Complete)
                throw std::runtime_error("inconsistent speech delivery summary");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
