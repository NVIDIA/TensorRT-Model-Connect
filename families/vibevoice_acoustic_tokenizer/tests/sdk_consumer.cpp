/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <trtmc/audio.hpp>
#include <vector>

namespace {
using WavHeader = std::array<unsigned char, 44>;

std::uint32_t little_endian(const WavHeader& header, std::size_t offset, std::size_t count) {
    std::uint32_t value = 0;
    for (std::size_t index = 0; index < count; ++index)
        value |= static_cast<std::uint32_t>(header[offset + index]) << (8 * index);
    return value;
}

bool tag(const WavHeader& header, std::size_t offset, std::string_view expected) {
    return std::equal(expected.begin(), expected.end(), header.begin() + offset);
}

std::vector<float> read_wav(const char* path) {
    std::ifstream file(path, std::ios::binary);
    WavHeader header{};
    file.read(reinterpret_cast<char*>(header.data()), header.size());
    if (!file || !tag(header, 0, "RIFF") || !tag(header, 8, "WAVEfmt ") ||
        !tag(header, 36, "data") || little_endian(header, 16, 4) != 16 ||
        little_endian(header, 20, 2) != 1 || little_endian(header, 22, 2) != 1 ||
        little_endian(header, 24, 4) != 24000 || little_endian(header, 28, 4) != 48000 ||
        little_endian(header, 32, 2) != 2 || little_endian(header, 34, 2) != 16)
        throw std::runtime_error("fixture must be a canonical 24 kHz mono PCM16 WAV");
    const auto size = little_endian(header, 40, 4);
    if (size == 0 || size % 2 != 0 || size > 448000 || little_endian(header, 4, 4) != size + 36)
        throw std::runtime_error("invalid fixture waveform size");
    std::vector<unsigned char> bytes(size);
    file.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
    if (!file || file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("fixture WAV payload does not match its header");
    std::vector<float> samples(size / 2);
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const int bits = bytes[2 * index] | (bytes[2 * index + 1] << 8);
        samples[index] = static_cast<float>(bits < 32768 ? bits : bits - 65536) / 32768.0F;
    }
    return samples;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: " << argv[0] << " BUNDLE RUNTIME_ROOT INPUT_WAV OUTPUT_PCM\n";
        return 2;
    }
    try {
        const auto output = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            const auto samples = read_wav(argv[3]);
            const auto model = trtmc::Model::load(argv[1], options);
            return model.task<trtmc::AudioToAudio>().run(
                {{{samples.data(), samples.size()}, 24000, 1}});
        }();

        std::ofstream file(argv[4], std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.samples().data()),
                   static_cast<std::streamsize>(output.samples().size() * sizeof(float)));
        file.close();
        if (!file)
            throw std::runtime_error("failed to write reconstructed PCM");
        std::cout << "{\"sample_rate\":" << output.sample_rate()
                  << ",\"channels\":" << output.channels() << ",\"frames\":" << output.frame_count()
                  << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
