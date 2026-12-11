/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <trtmc/audio.hpp>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: test_pocket_tts_sdk_cpp <bundle> <runtime> <prompt.txt> <pcm.f32>\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3], std::ios::binary);
        if (!input)
            throw std::runtime_error("Could not open the synthesis prompt");
        const std::string text{std::istreambuf_iterator<char>(input), {}};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToSpeech>();
        const trtmc::Config deterministic{{"temperature", 0.0}};
        const auto rendered = task.run({text, "en"}, deterministic);
        const auto audio = rendered.samples();
        if (rendered.channels() != 1 || rendered.sample_rate() != 24000 || audio.empty() ||
            !std::all_of(audio.begin(), audio.end(),
                         [](float sample) { return std::isfinite(sample); }))
            throw std::runtime_error("Unexpected Pocket TTS audio format or samples");
        const std::vector<float> original(audio.begin(), audio.end());
        const auto repeat = task.run({text, {}}, deterministic);
        const auto repeated = repeat.samples();
        if (!std::equal(original.begin(), original.end(), repeated.begin(), repeated.end()) ||
            !std::equal(original.begin(), original.end(), audio.begin(), audio.end()))
            throw std::runtime_error("Deterministic synthesis or retained output changed");
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(audio.data()),
                     static_cast<std::streamsize>(audio.size() * sizeof(float)));
        if (!output)
            throw std::runtime_error("Could not write Pocket TTS PCM");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
