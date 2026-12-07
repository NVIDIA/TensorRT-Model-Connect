/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite_speech_plus/runtime/mel.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            return 1;
        std::ifstream settings(argv[1]);
        const auto j = nlohmann::json::parse(settings);
        trtmc::granite_speech_plus::MelConfig c{j.at("window").get<std::vector<float>>(),
                                                j.at("mel_filters").get<std::vector<float>>()};
        std::vector<float> samples(66560);
        std::ifstream input(argv[2], std::ios::binary);
        input.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float));
        if (!input)
            return 1;
        const auto values =
            trtmc::granite_speech_plus::mel_features(samples.data(), samples.size(), c);
        std::ofstream output(argv[3], std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        return !output;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
