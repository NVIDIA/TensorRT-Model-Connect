/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sdk_fixture.h"

#include <algorithm>
#include <iostream>
#include <trtmc/trtmc.hpp>

int main(int argc, char** argv) {
    music_fixture f{};
    bool passed = false;
    if (load_music_fixture(argc, argv, &f)) {
        try {
            trtmc::LoadOptions load;
            load.runtime_root = argv[2];
            trtmc::Config config{{"max_new_tokens", f.budget}, {"seed", f.seed}};
            if (f.description)
                config.add("description", std::string_view{f.description, f.description_size});
            const auto task = trtmc::Model::load(argv[1], load).task<trtmc::TextToAudio>();
            const auto result = task.run({std::string(f.lyrics, f.lyrics_size)}, config);
            const auto samples = result.samples();
            passed =
                result.sample_rate() == f.rate && result.channels() == f.channels &&
                std::equal(samples.begin(), samples.end(), f.samples, f.samples + f.sample_count);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
        }
    }
    free_music_fixture(&f);
    if (!passed)
        std::cerr << "MiniMax-Music3 C++17 waveform check failed\n";
    return passed ? 0 : 1;
}
