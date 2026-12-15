/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/audioflamingo3/runtime/wav.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace trtmc::audioflamingo3 {
namespace {

constexpr uint16_t kPcm = 1;
constexpr uint16_t kFloat = 3;
constexpr uint16_t kExtensible = 0xfffe;

uint32_t le32(const std::vector<char>& bytes, std::size_t at) {
    uint32_t value = 0;
    for (int i = 3; i >= 0; --i)
        value = (value << 8) | static_cast<unsigned char>(bytes[at + static_cast<std::size_t>(i)]);
    return value;
}

uint16_t le16(const std::vector<char>& bytes, std::size_t at) {
    return static_cast<uint16_t>(static_cast<unsigned char>(bytes[at]) |
                                 (static_cast<unsigned char>(bytes[at + 1]) << 8));
}

bool tag(const std::vector<char>& bytes, std::size_t at, const char* name) {
    return std::memcmp(bytes.data() + at, name, 4) == 0;
}

} // namespace

WavAudio parse_wav(const std::vector<char>& bytes) {
    if (bytes.size() < 12 || !tag(bytes, 0, "RIFF") || !tag(bytes, 8, "WAVE"))
        throw std::invalid_argument("audio file is not a RIFF/WAVE file");
    const uint64_t riff_end = uint64_t{8} + le32(bytes, 4);
    if (riff_end < 12 || riff_end > bytes.size())
        throw std::invalid_argument("invalid WAVE RIFF length");
    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    const char* data = nullptr;
    std::size_t data_size = 0;
    for (std::size_t at = 12; at < riff_end;) {
        if (riff_end - at < 8)
            throw std::invalid_argument("incomplete WAVE chunk header");
        const uint32_t size = le32(bytes, at + 4);
        const std::size_t body = at + 8;
        const uint64_t padded_size = static_cast<uint64_t>(size) + (size & 1U);
        if (padded_size > riff_end - body)
            throw std::invalid_argument("WAVE chunk exceeds the RIFF container");
        if (tag(bytes, at, "fmt ")) {
            if (size < 16)
                throw std::invalid_argument("WAVE fmt chunk is too short");
            format = le16(bytes, body);
            channels = le16(bytes, body + 2);
            rate = le32(bytes, body + 4);
            bits = le16(bytes, body + 14);
            if (format == kExtensible) {
                if (size < 40)
                    throw std::invalid_argument("WAVE extensible fmt chunk is too short");
                const auto extension = le16(bytes, body + 16);
                if (extension < 22 || extension > size - 18)
                    throw std::invalid_argument("WAVE extensible fmt chunk has an invalid cbSize");
                constexpr unsigned char guid_tail[] = {0, 0, 0,    0, 0x10, 0,    0x80,
                                                       0, 0, 0xaa, 0, 0x38, 0x9b, 0x71};
                format = le16(bytes, body + 24);
                if ((format != kPcm && format != kFloat) ||
                    std::memcmp(bytes.data() + body + 26, guid_tail, sizeof(guid_tail)) != 0)
                    throw std::invalid_argument(
                        "WAVE extensible fmt chunk has an unsupported subtype");
            }
        } else if (tag(bytes, at, "data")) {
            data = bytes.data() + body;
            data_size = size;
        }
        at = body + static_cast<std::size_t>(padded_size);
    }
    if (data == nullptr || channels == 0 || rate == 0)
        throw std::invalid_argument("WAVE file has no fmt or data chunk");
    const bool pcm = format == kPcm && (bits == 16 || bits == 32);
    const bool ieee = format == kFloat && bits == 32;
    if (!pcm && !ieee)
        throw std::invalid_argument("WAVE samples must be 16-bit or 32-bit PCM, or 32-bit float");
    const std::size_t width = bits / 8;
    if (data_size % (width * channels) != 0)
        throw std::invalid_argument("WAVE data is not a whole number of frames");
    WavAudio audio;
    audio.sample_rate = rate;
    audio.channels = channels;
    audio.samples.resize(data_size / width);
    for (std::size_t i = 0; i < audio.samples.size(); ++i) {
        const char* value = data + i * width;
        if (ieee) {
            std::memcpy(&audio.samples[i], value, sizeof(float));
        } else if (bits == 16) {
            int16_t sample = 0;
            std::memcpy(&sample, value, sizeof(sample));
            audio.samples[i] = static_cast<float>(sample) / 32768.0F;
        } else {
            int32_t sample = 0;
            std::memcpy(&sample, value, sizeof(sample));
            audio.samples[i] = static_cast<float>(static_cast<double>(sample) / 2147483648.0);
        }
    }
    return audio;
}

WavAudio read_wav(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::invalid_argument("cannot open audio file " + path);
    const auto file_size = file.tellg();
    file.seekg(0);
    std::vector<char> bytes(12);
    if (!file.read(bytes.data(), 12) || !tag(bytes, 0, "RIFF") || !tag(bytes, 8, "WAVE"))
        throw std::invalid_argument("audio file is not a RIFF/WAVE file");
    const uint64_t riff_end = uint64_t{8} + le32(bytes, 4);
    if (file_size < 12 || riff_end < 12 || riff_end > static_cast<uint64_t>(file_size))
        throw std::invalid_argument("invalid WAVE RIFF length");
    bytes.resize(static_cast<std::size_t>(riff_end));
    if (!file.read(bytes.data() + 12, static_cast<std::streamsize>(riff_end - 12)))
        throw std::invalid_argument("incomplete WAVE RIFF container");
    return parse_wav(bytes);
}

} // namespace trtmc::audioflamingo3
