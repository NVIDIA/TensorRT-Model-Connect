/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/video.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToAudioVideo>();
        auto result = task.run({input.at("prompt").get<std::string>()},
                               {{"seed", input.at("seed").get<int64_t>()}});
        auto frames = result.frames();
        auto audio = result.audio();
        if (frames.empty())
            throw std::runtime_error("joy_echo SDK returned no frames");
        std::ofstream video_file(std::string(argv[4]) + ".video.f32", std::ios::binary);
        for (const auto& frame : frames)
            video_file.write(reinterpret_cast<const char*>(frame.pixels),
                             static_cast<size_t>(frame.height) * frame.width * frame.channels *
                                 sizeof(float));
        std::ofstream audio_file(std::string(argv[4]) + ".audio.f32", std::ios::binary);
        audio_file.write(reinterpret_cast<const char*>(audio.samples.data()),
                         audio.samples.size() * sizeof(float));
        std::vector<double> timestamps(result.timestamps_seconds().begin(),
                                       result.timestamps_seconds().end());
        std::ofstream(argv[4]) << nlohmann::json{{"height", frames[0].height},
                                                 {"width", frames[0].width},
                                                 {"channels", frames[0].channels},
                                                 {"frames", frames.size()},
                                                 {"timestamps", timestamps},
                                                 {"sample_rate", audio.sample_rate.value_or(0)},
                                                 {"audio_channels", audio.channels},
                                                 {"audio_values", audio.samples.size()},
                                                 {"audio_start_seconds",
                                                  result.audio_start_seconds()}}
                                      .dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
