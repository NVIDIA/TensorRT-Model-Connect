/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics/runtime/preprocess.h"
#include "families/idefics/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 7)
        throw std::invalid_argument(
            "expected tokenizer, prompt, RGB input, height, width and output");
    std::ifstream tokenizer_file(argv[1], std::ios::binary);
    const std::string model{std::istreambuf_iterator<char>(tokenizer_file), {}};
    trtmc::idefics::Tokenizer tokenizer(model);
    for (const auto id : tokenizer.encode_prompt(argv[2]))
        std::cout << id << ' ';
    std::cout << '\n';

    const auto h = std::stoul(argv[4]);
    const auto w = std::stoul(argv[5]);
    if (h == 0 || w == 0 || h > 4096 || w > 4096)
        throw std::invalid_argument("unsupported test input size");
    std::vector<float> pixels(h * w * 3);
    std::ifstream image(argv[3], std::ios::binary);
    image.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
    if (!image || image.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid test input file size");
    const auto output = trtmc::idefics::preprocess(pixels.data(), pixels.size(), h, w, 224);
    std::ofstream out(argv[6], std::ios::binary);
    out.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float));
    if (!out)
        throw std::runtime_error("failed to write preprocessed test input");
}
