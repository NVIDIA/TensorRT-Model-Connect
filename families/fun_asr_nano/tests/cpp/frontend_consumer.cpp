/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/fun_asr_nano/runtime/fbank.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            return 2;
        std::ifstream file(argv[1]);
        const auto json = nlohmann::json::parse(file);
        trtmc::fun_asr_nano::FbankConfig c;
        c.window = json.at("window").get<std::vector<float>>();
        c.mel_filters = json.at("mel_filters").get<std::vector<float>>();
        std::ifstream audio(argv[2], std::ios::binary | std::ios::ate);
        const auto size = audio.tellg();
        audio.seekg(0);
        if (size <= 0 || size % 4)
            return 2;
        std::vector<float> samples(static_cast<std::size_t>(size) / 4);
        audio.read(reinterpret_cast<char*>(samples.data()), size);
        if (!audio)
            return 2;
        const auto features =
            trtmc::fun_asr_nano::compute_lfr_features(samples.data(), samples.size(), c);
        std::ofstream output(argv[3], std::ios::binary);
        output.write(reinterpret_cast<const char*>(features.data()),
                     features.size() * sizeof(float));
        return output ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
