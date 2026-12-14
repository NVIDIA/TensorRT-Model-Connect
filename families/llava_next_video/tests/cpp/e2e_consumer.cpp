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
            throw std::invalid_argument("usage: llava_next_video_e2e BUNDLE ROOT INPUTS");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        if (!requests.is_array() || requests.empty())
            throw std::invalid_argument("expected a nonempty request fixture");
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IVideoLanguageGeneration*>(model.get());
        if (!task)
            throw std::runtime_error("missing video-language Task");
        constexpr int count = 336 * 336 * 3;
        auto results = nlohmann::json::array();
        std::vector<std::vector<std::uint8_t>> first;
        for (const auto& request : requests) {
            std::vector<std::vector<std::uint8_t>> bytes;
            std::vector<std::vector<float>> floats;
            for (const auto& path : request.at("files")) {
                bytes.emplace_back(count);
                std::ifstream input(path.get<std::string>(), std::ios::binary);
                input.read(reinterpret_cast<char*>(bytes.back().data()), count);
                if (!input)
                    throw std::runtime_error("cannot read RGB fixture");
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
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = request.at("max_new_tokens");
            const auto output =
                task->generate_video(request.at("prompt"), {frames.data(), frames.size()}, config);
            results.push_back({{"text", output.text}, {"token_ids", output.token_ids}});
            if (first.empty())
                first = bytes;
        }
        std::vector<float> floats(count);
        for (int i = 0; i < count; ++i)
            floats[i] = first[0][i] / 255.F;
        for (int mode = 0; mode < 13; ++mode) {
            auto pixels = floats;
            std::vector<trtmc::VideoFrameView> frames{
                {pixels.data(), count, 336, 336, trtmc::VideoFrameFormat::kRgbFloat32},
                {first[1].data(), count, 336, 336, trtmc::VideoFrameFormat::kRgb8}};
            auto prompt = requests[0].at("prompt").get<std::string>();
            trtmc::TextGenerationConfig config;
            config.max_new_tokens = requests[0].at("max_new_tokens");
            if (mode == 0)
                frames[0].pixels = nullptr;
            if (mode == 1)
                frames[0].element_count = count - 1;
            if (mode == 2)
                frames[0].height = 335;
            if (mode == 3)
                frames.resize(1);
            if (mode == 4)
                pixels[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 5)
                pixels[0] = 1.1F;
            if (mode == 6)
                frames[0].format = static_cast<trtmc::VideoFrameFormat>(99);
            if (mode == 7)
                prompt = std::string(10000, 'a');
            if (mode == 8)
                config.max_new_tokens = 0;
            if (mode == 9)
                config.top_k = 2;
            if (mode == 10)
                config.eos_token_id = 99;
            if (mode == 11)
                prompt = "<video>";
            if (mode == 12)
                config.system_prompt = "unsupported";
            bool rejected = false;
            try {
                task->generate_video(prompt, {frames.data(), frames.size()}, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("accepted invalid video/generation request");
        }
        std::vector<trtmc::VideoFrameView> frames;
        for (const auto& bytes : first)
            frames.push_back(
                {bytes.data(), bytes.size(), 336, 336, trtmc::VideoFrameFormat::kRgb8});
        trtmc::TextGenerationConfig config;
        config.max_new_tokens = requests[0].at("max_new_tokens");
        const auto recovered =
            task->generate_video(requests[0].at("prompt"), {frames.data(), frames.size()}, config);
        if (recovered.text != results[0].at("text") ||
            recovered.token_ids != results[0].at("token_ids").get<std::vector<std::int32_t>>())
            throw std::runtime_error("state leaked after rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
