/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <trtmc/audio.hpp>

int main(int argc, char** argv) {
    if (argc != 3 && argc != 6)
        return 2;
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextToSpeech>();
        if (argc == 3)
            return 0;
        const trtmc::Config config{{"seed", static_cast<std::int64_t>(std::stoll(argv[4]))}};
        const auto result = task.run({argv[3], "en"}, config);
        const auto samples = result.samples();
        if (result.sample_rate() != 24000 || result.channels() != 1 || samples.empty() ||
            !std::all_of(samples.begin(), samples.end(),
                         [](float sample) { return std::isfinite(sample); }))
            return 1;
        std::ofstream output(argv[5], std::ios::binary);
        output.write(reinterpret_cast<const char*>(samples.data()),
                     static_cast<std::streamsize>(samples.size() * sizeof(float)));
        output.close();
        return output ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
