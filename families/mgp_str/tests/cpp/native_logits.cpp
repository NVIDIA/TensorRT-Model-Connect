/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Uninstalled test-only helper (built only under TRTMC_BUILD_TESTS) that reads
// runtime.json + raw uint8 RGB pixels from stdin, runs C++ parse_runtime_config
// + preprocess, and writes the resulting CHW float32 tensor to stdout.
#include "families/mgp_str/runtime/pipeline.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint32_t parse_dim(const char* raw) {
    const std::string text(raw);
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || value == 0 ||
        value > static_cast<unsigned long long>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("invalid positive int32 dimension");
    return static_cast<std::uint32_t>(value);
}

void read_exact_stdin(char* dst, std::size_t count) {
    std::cin.read(dst, static_cast<std::streamsize>(count));
    if (!std::cin || static_cast<std::size_t>(std::cin.gcount()) != count)
        throw std::runtime_error("unexpected EOF reading stdin payload");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " JSON_LEN HEIGHT WIDTH < stdin > stdout\n";
        return 2;
    }
    try {
        const auto json_len = parse_dim(argv[1]);
        const auto height = parse_dim(argv[2]);
        const auto width = parse_dim(argv[3]);
        if (json_len > trtmc::mgp_str::kMaxRuntimeJsonBytes)
            throw std::invalid_argument("runtime.json length exceeds cap");
        const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
        if (height > limit / width / 3)
            throw std::invalid_argument("image dimensions overflow streamsize");

        std::string runtime_json(json_len, '\0');
        read_exact_stdin(runtime_json.data(), json_len);
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(height) * width * 3);
        read_exact_stdin(reinterpret_cast<char*>(rgb.data()), rgb.size());
        if (std::cin.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing bytes on stdin");

        const auto config = trtmc::mgp_str::parse_runtime_config(runtime_json);
        trtmc::internal::ImageView view;
        view.data = rgb.data();
        view.byte_size = rgb.size();
        view.height = height;
        view.width = width;
        view.channels = 3;
        view.format = trtmc::internal::ImageFormat::UInt8;
        const auto pixels = trtmc::mgp_str::preprocess(view, config.preprocess);

        std::cout.write(reinterpret_cast<const char*>(pixels.data()),
                        static_cast<std::streamsize>(pixels.size() * sizeof(float)));
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write preprocessed tensor to stdout");
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
