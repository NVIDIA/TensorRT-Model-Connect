/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/x_clip/runtime/frontend.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>

int main(int argc, char** argv) {
    using namespace trtmc;
    using namespace trtmc::x_clip;
    const auto mode = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    if (argc == 6 && (mode == "--pixels" || mode == "--float-pixels")) {
        try {
            const auto height = std::stoul(argv[4]);
            const auto width = std::stoul(argv[5]);
            if (height < 1 || width < 1 || height > 4096 || width > 4096)
                return 2;
            const bool floating = mode == "--float-pixels";
            const auto bytes =
                height * width * 3 * (floating ? sizeof(float) : sizeof(std::uint8_t));
            std::vector<std::uint8_t> pixels(bytes);
            std::ifstream file(argv[2], std::ios::binary);
            file.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
            if (!file || file.peek() != EOF)
                return 2;
            const internal::ImageView view{pixels.data(),
                                           pixels.size(),
                                           static_cast<std::uint32_t>(height),
                                           static_cast<std::uint32_t>(width),
                                           3,
                                           floating ? internal::ImageFormat::Float32
                                                    : internal::ImageFormat::UInt8};
            std::vector<float> result(kFrameElements);
            prepare_frame(view, result.data());
            std::ofstream output(argv[3], std::ios::binary);
            output.write(reinterpret_cast<const char*>(result.data()),
                         result.size() * sizeof(float));
            return output ? 0 : 2;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc >= 3) {
        try {
            std::ifstream file(argv[1], std::ios::binary);
            if (!file)
                throw std::runtime_error("cannot read tokenizer test snapshot");
            const std::string source{std::istreambuf_iterator<char>(file), {}};
            const Tokenizer tokenizer(source);
            for (int i = 2; i < argc; ++i) {
                const auto encoded = tokenizer.encode(argv[i]);
                std::cout << encoded.eos_index;
                for (const auto id : encoded.ids)
                    std::cout << ' ' << id;
                std::cout << '\n';
            }
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    std::vector<float> frame(kFrameSize * kFrameSize * 3);
    frame[0] = 1.0F;
    const internal::ImageView view{frame.data(),
                                   frame.size() * sizeof(float),
                                   kFrameSize,
                                   kFrameSize,
                                   3,
                                   internal::ImageFormat::Float32};
    std::vector<float> output(frame.size());
    prepare_frame(view, output.data());
    if (std::abs(output[0] - (1.0F - 0.485F) / 0.229F) > 1e-6F ||
        std::abs(output[kFrameSize * kFrameSize] - (-0.456F / 0.224F)) > 1e-6F) {
        std::cerr << "RGB normalization or channel order mismatch\n";
        return 1;
    }
    frame.back() = std::numeric_limits<float>::infinity();
    try {
        prepare_frame(view, output.data());
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "nonfinite input reached preprocessing arithmetic\n";
    return 1;
}
