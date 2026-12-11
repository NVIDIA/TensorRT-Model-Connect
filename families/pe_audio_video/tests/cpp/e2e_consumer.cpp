/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: pe_audio_video_e2e BUNDLE ROOT REQUESTS");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IAudioVideoTextEmbedding*>(model.get());
        if (!task)
            throw std::runtime_error("pe_audio_video missing audiovisual embedding Task");
        constexpr int count = 336 * 336 * 3;
        auto results = nlohmann::json::array();
        std::vector<float> first_audio;
        std::vector<std::vector<std::uint8_t>> first_bytes;
        for (const auto& request : requests) {
            std::vector<float> audio(96000);
            std::ifstream input(request.at("audio_file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(audio.data()), audio.size() * sizeof(float));
            if (!input)
                throw std::runtime_error("cannot read audio fixture");
            std::vector<std::vector<std::uint8_t>> bytes;
            std::vector<std::vector<float>> floats;
            for (const auto& path : request.at("frame_files")) {
                bytes.emplace_back(count);
                std::ifstream image(path.get<std::string>(), std::ios::binary);
                image.read(reinterpret_cast<char*>(bytes.back().data()), count);
                if (!image)
                    throw std::runtime_error("cannot read frame fixture");
                floats.emplace_back(count);
                for (int i = 0; i < count; ++i)
                    floats.back()[i] = bytes.back()[i] / 255.F;
            }
            std::vector<trtmc::VideoFrameView> frames;
            const auto format = request.at("format").get<std::string>();
            for (std::size_t i = 0; i < bytes.size(); ++i) {
                const bool byte = format == "u8" || (format == "mixed" && i == 0);
                frames.push_back(
                    {byte ? static_cast<const void*>(bytes[i].data())
                          : static_cast<const void*>(floats[i].data()),
                     count, 336, 336,
                     byte ? trtmc::VideoFrameFormat::kRgb8 : trtmc::VideoFrameFormat::kRgbFloat32});
            }
            const auto av = task->embed_audio_video({audio.data(), audio.size()}, 48000,
                                                    {frames.data(), frames.size()});
            const auto text = task->embed_text(request.at("text"));
            results.push_back({{"media", av.data},
                               {"text", text.data},
                               {"media_dim", av.dim},
                               {"text_dim", text.dim}});
            if (first_audio.empty()) {
                first_audio = audio;
                first_bytes = bytes;
            }
        }
        std::vector<std::vector<float>> first(2, std::vector<float>(count));
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < count; ++i)
                first[f][i] = first_bytes[f][i] / 255.F;
        for (int mode = 0; mode < 14; ++mode) {
            auto audio = first_audio;
            auto pixels = first;
            std::vector<trtmc::VideoFrameView> frames;
            for (const auto& values : pixels)
                frames.push_back(
                    {values.data(), values.size(), 336, 336, trtmc::VideoFrameFormat::kRgbFloat32});
            if (mode == 1)
                audio.resize(95999);
            if (mode == 3)
                audio[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 4)
                audio[0] = 1.1F;
            if (mode == 5)
                frames.resize(1);
            if (mode == 6)
                frames[0].pixels = nullptr;
            if (mode == 7)
                frames[0].element_count = count - 1;
            if (mode == 8)
                frames[0].height = 335;
            if (mode == 9)
                frames[0].format = static_cast<trtmc::VideoFrameFormat>(99);
            if (mode == 10)
                pixels[0][0] = std::numeric_limits<float>::infinity();
            if (mode == 11)
                pixels[0][0] = -0.1F;
            bool rejected = false;
            try {
                if (mode == 12)
                    task->embed_text(std::string(10000, 'a'));
                else if (mode == 13)
                    task->embed_text(std::string(1, static_cast<char>(0xff)));
                else
                    task->embed_audio_video({mode == 0 ? nullptr : audio.data(), audio.size()},
                                            mode == 2 ? 16000 : 48000,
                                            {frames.data(), frames.size()});
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("pe_audio_video accepted unsupported request");
        }
        std::vector<trtmc::VideoFrameView> frames;
        for (const auto& pixels : first_bytes)
            frames.push_back(
                {pixels.data(), pixels.size(), 336, 336, trtmc::VideoFrameFormat::kRgb8});
        if (task->embed_audio_video({first_audio.data(), first_audio.size()}, 48000,
                                    {frames.data(), frames.size()})
                    .data != results[0].at("media").get<std::vector<float>>() ||
            task->embed_text(requests[0].at("text")).data !=
                results[0].at("text").get<std::vector<float>>())
            throw std::runtime_error("pe_audio_video state leaked after rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
