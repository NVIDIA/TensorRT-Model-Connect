/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llava_next_video/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: llava_next_video_preprocess INPUT FORMAT OUTPUT");
        constexpr int count = 2 * 336 * 336 * 3;
        std::vector<float> floats(count);
        std::vector<std::uint8_t> bytes(count);
        const bool byte = std::string(argv[2]) == "u8";
        std::ifstream input(argv[1], std::ios::binary);
        if (byte)
            input.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
        else
            input.read(reinterpret_cast<char*>(floats.data()), floats.size() * sizeof(float));
        if (!input)
            throw std::runtime_error("cannot read frames");
        std::vector<trtmc::VideoFrameView> frames;
        for (int f = 0; f < 2; ++f)
            frames.push_back(
                {byte ? static_cast<const void*>(bytes.data() + f * count / 2)
                      : static_cast<const void*>(floats.data() + f * count / 2),
                 count / 2, 336, 336,
                 byte ? trtmc::VideoFrameFormat::kRgb8 : trtmc::VideoFrameFormat::kRgbFloat32});
        const auto result = trtmc::llava_next_video::preprocess(
            {frames.data(), frames.size()}, {0.48145466F, 0.4578275F, 0.40821073F},
            {0.26862954F, 0.26130258F, 0.27577711F});
        std::ofstream output(argv[3], std::ios::binary);
        output.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("cannot write normalized frames");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
