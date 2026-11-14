/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan_video/runtime/bpe.h"
#include "families/hunyuan_video/runtime/clip.h"

#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: hunyuan_video_tokenizer LLAMA CLIP ENTITIES INPUTS");
        std::ifstream a(argv[1]), b(argv[2]), c(argv[3]), inputs(argv[4]);
        trtmc::hunyuan_video::BpeTokenizer llama(nlohmann::json::parse(a));
        trtmc::hunyuan_video::ClipTokenizer clip(nlohmann::json::parse(b),
                                                 nlohmann::json::parse(c));
        auto result = nlohmann::json::array();
        for (const auto& text : nlohmann::json::parse(inputs))
            result.push_back({{"llama", llama.encode(trtmc::hunyuan_video::llama_prompt(text))},
                              {"clip", clip.encode(text)}});
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
