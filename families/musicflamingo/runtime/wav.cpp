/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicflamingo/runtime/wav.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace trtmc::musicflamingo {
namespace {

std::uint32_t little_endian(const unsigned char* bytes, unsigned size) {
    std::uint32_t value = 0;
    for (unsigned i = 0; i < size; ++i)
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    return value;
}

template <std::size_t Size>
std::array<unsigned char, Size> read_bytes(std::istream& file) {
    std::array<unsigned char, Size> bytes{};
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
        throw std::invalid_argument("WAV is truncated");
    return bytes;
}

bool tag_is(const unsigned char* bytes, std::string_view value) {
    return std::string_view(reinterpret_cast<const char*>(bytes), 4) == value;
}

std::uint32_t read_pcm_format(std::istream& file, std::uint32_t size) {
    constexpr std::uint16_t kPcm = 1;
    constexpr std::uint16_t kExtensible = 0xfffe;
    constexpr std::uint16_t kExtensionBytes = 22;
    constexpr std::array<unsigned char, 16> kPcmGuid{1,    0, 0, 0,    0, 0,    0x10, 0,
                                                     0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71};
    if (size < 16)
        throw std::invalid_argument("WAV format chunk is too small");
    const auto format = read_bytes<16>(file);
    const auto* data = format.data();
    if (little_endian(data + 2, 2) != 1 || little_endian(data + 4, 4) != 16000 ||
        little_endian(data + 8, 4) != 32000 || little_endian(data + 12, 2) != 2 ||
        little_endian(data + 14, 2) != 16)
        throw std::invalid_argument("expected 16 kHz mono PCM16 WAV format");
    const auto tag = little_endian(data, 2);
    if (tag == kPcm)
        return format.size();
    if (tag != kExtensible || size < 18 + kExtensionBytes)
        throw std::invalid_argument("WAV format must use PCM or extensible PCM");
    const auto extension = read_bytes<2 + kExtensionBytes>(file);
    const auto extension_size = little_endian(extension.data(), 2);
    if (extension_size < kExtensionBytes || extension_size > size - 18 ||
        little_endian(extension.data() + 2, 2) != 16 ||
        !std::equal(kPcmGuid.begin(), kPcmGuid.end(), extension.begin() + 8))
        throw std::invalid_argument("invalid WAV extensible PCM16 format");
    return format.size() + extension.size();
}

} // namespace

std::vector<float> read_pcm16_wav(std::istream& file) {
    const auto header = read_bytes<12>(file);
    const std::uint64_t riff_size = little_endian(header.data() + 4, 4);
    if (!tag_is(header.data(), "RIFF") || !tag_is(header.data() + 8, "WAVE") || riff_size < 4)
        throw std::invalid_argument("expected a RIFF WAVE file");

    file.seekg(0, std::ios::end);
    if (file.tellg() != static_cast<std::streamoff>(riff_size + 8))
        throw std::invalid_argument("WAV RIFF length does not match the file");
    file.seekg(12, std::ios::beg);
    std::uint64_t remaining = riff_size - 4;
    bool have_format = false;
    std::streampos data_offset{-1};
    std::uint32_t length = 0;
    while (remaining != 0) {
        if (remaining < 8)
            throw std::invalid_argument("WAV chunk header is truncated");
        const auto chunk = read_bytes<8>(file);
        remaining -= chunk.size();
        const auto size = little_endian(chunk.data() + 4, 4);
        const auto padded = static_cast<std::uint64_t>(size) + (size & 1U);
        if (padded > remaining)
            throw std::invalid_argument("WAV chunk exceeds its RIFF container");
        std::uint64_t unread = padded;
        if (tag_is(chunk.data(), "fmt ")) {
            if (have_format)
                throw std::invalid_argument("WAV contains multiple format chunks");
            unread -= read_pcm_format(file, size);
            have_format = true;
        } else if (tag_is(chunk.data(), "data")) {
            if (data_offset != std::streampos{-1} || size == 0 || size % 2)
                throw std::invalid_argument("WAV has invalid data size or multiple data chunks");
            data_offset = file.tellg();
            constexpr std::uint32_t kMaxPcmBytes = 16000U * 1200U * 2U;
            length = std::min(size, kMaxPcmBytes);
        }
        file.seekg(static_cast<std::streamoff>(unread), std::ios::cur);
        if (!file)
            throw std::invalid_argument("cannot seek to the next WAV chunk");
        remaining -= padded;
    }

    if (!have_format || data_offset == std::streampos{-1})
        throw std::invalid_argument("WAV is missing format or PCM data");
    file.seekg(data_offset);
    std::vector<unsigned char> bytes(length);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
        throw std::invalid_argument("WAV PCM data is truncated");
    std::vector<float> result(length / 2);
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto bits = little_endian(bytes.data() + 2 * i, 2);
        const auto signed_sample = static_cast<std::int32_t>(bits) - (bits > 32767 ? 65536 : 0);
        result[i] = static_cast<float>(signed_sample) / 32768.0F;
    }
    return result;
}

std::vector<float> read_pcm16_wav(const char* path) {
    std::ifstream file(path, std::ios::binary);
    return read_pcm16_wav(file);
}

} // namespace trtmc::musicflamingo
