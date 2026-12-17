/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio_video/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: pe_audio_video_tokenizer TOKENIZER INPUTS");
        std::ifstream description(argv[1]), input(argv[2]);
        trtmc::pe_audio_video::Tokenizer tokenizer(nlohmann::json::parse(description));
        auto result = nlohmann::json::array();
        for (const auto& text : nlohmann::json::parse(input))
            result.push_back(tokenizer.encode(text));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
