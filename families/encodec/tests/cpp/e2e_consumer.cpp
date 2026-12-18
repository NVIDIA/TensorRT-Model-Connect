/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_consumer.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/audio.h>

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: encodec_e2e BUNDLE RUNTIME_ROOT REQUESTS");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IAudioCodec*>(loaded.get());
        if (!task || (std::string(task->task()) != "audio_codec" &&
                      std::string(task->task()) != "audio_to_codec_tokens" &&
                      std::string(task->task()) != "codec_tokens_to_audio"))
            throw std::runtime_error("EnCodec does not expose IAudioCodec");
        nlohmann::json results = nlohmann::json::array();
        std::vector<float> first;
        trtmc::AudioCodecTokens first_codes;
        trtmc::AudioResult first_audio;
        for (const auto& request : requests) {
            const int count = request.at("samples");
            if (count < 1 || count > 6400)
                throw std::invalid_argument("invalid audio fixture size");
            std::vector<float> samples(count);
            std::ifstream input(request.at("file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float));
            if (!input)
                throw std::runtime_error("cannot read PCM fixture");
            auto codes = task->encode({{samples.data(), samples.size()}, 24000, 1, 0});
            auto audio = task->decode(codes);
            if (audio.num_samples != count || audio.samples.size() != samples.size() ||
                audio.num_channels != 1 || audio.sample_rate != 24000)
                throw std::runtime_error("EnCodec did not preserve original PCM geometry");
            if (results.empty()) {
                first = samples;
                first_codes = codes;
                first_audio = audio;
            }
            results.push_back({{"codes", codes.codes},
                               {"codebooks", codes.codebooks},
                               {"frames", codes.frames},
                               {"audio_frames", codes.audio_frames},
                               {"sample_rate", codes.sample_rate},
                               {"channels", codes.channels},
                               {"codec_id", codes.codec_id},
                               {"pcm", audio.samples}});
        }
        auto recovered = [&] {
            auto codes = task->encode({{first.data(), first.size()}, 24000, 1, 2});
            if (codes.codes != first_codes.codes ||
                task->decode(codes).samples != first_audio.samples)
                throw std::runtime_error("EnCodec request state leaked after rejection");
        };
        for (int mode = 0; mode < 7; ++mode) {
            auto samples = first;
            if (mode == 4)
                samples.resize(6401);
            if (mode == 5)
                samples[0] = std::numeric_limits<float>::quiet_NaN();
            trtmc::AudioCodecRequest request{{samples.data(), samples.size()}, 24000, 1, 0};
            if (mode == 0)
                request.samples = {nullptr, samples.size()};
            if (mode == 1)
                request.samples = {};
            if (mode == 2)
                request.sample_rate = 8000;
            if (mode == 3)
                request.channels = 2;
            if (mode == 6)
                request.num_codebooks = 8;
            bool rejected = false;
            try {
                (void)task->encode(request);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("EnCodec accepted invalid PCM request");
            recovered();
        }
        for (int mode = 0; mode < 12; ++mode) {
            auto codes = first_codes;
            switch (mode) {
            case 0:
                codes.codec_id = "different-checkpoint";
                break;
            case 1:
                codes.codebooks = 8;
                break;
            case 2:
                codes.channels = 2;
                break;
            case 3:
                codes.sample_rate = 8000;
                break;
            case 4:
                codes.frames = 0;
                break;
            case 5:
                codes.frames = 21;
                break;
            case 6:
                codes.audio_frames = 0;
                break;
            case 7:
                codes.audio_frames = codes.frames * 320 + 1;
                break;
            case 8:
                codes.codes.pop_back();
                break;
            case 9:
                codes.codes[0] = -1;
                break;
            case 10:
                codes.codes[0] = 1024;
                break;
            case 11:
                codes.audio_frames = (codes.frames - 1) * 320;
                break;
            }
            bool rejected = false;
            try {
                (void)task->decode(codes);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("EnCodec accepted invalid codebook metadata");
            recovered();
        }
        check_encodec_sdk(argv[1], argv[2], requests, results);
        for (auto& item : results)
            item["tested_tasks"] = {TRTMC_TASK_CODEC_TOKENS_TO_AUDIO};
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
