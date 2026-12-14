/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "transcript.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace trtmc::kyutai_speech_to_text {
namespace {

bool valid_utf8(const std::string& bytes) {
    std::size_t pos = 0;
    while (pos < bytes.size()) {
        const auto lead = static_cast<unsigned char>(bytes[pos++]);
        if (lead <= 0x7f)
            continue;
        int continuation;
        unsigned low = 0x80;
        unsigned high = 0xbf;
        if (lead >= 0xc2 && lead <= 0xdf) {
            continuation = 1;
        } else if (lead >= 0xe0 && lead <= 0xef) {
            continuation = 2;
            low = lead == 0xe0 ? 0xa0 : low;
            high = lead == 0xed ? 0x9f : high;
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            continuation = 3;
            low = lead == 0xf0 ? 0x90 : low;
            high = lead == 0xf4 ? 0x8f : high;
        } else {
            return false;
        }
        for (int i = 0; i < continuation; ++i) {
            if (pos == bytes.size())
                return false;
            const auto value = static_cast<unsigned char>(bytes[pos++]);
            if (value < low || value > high)
                return false;
            low = 0x80;
            high = 0xbf;
        }
    }
    return true;
}

void flush_bytes(std::string& text, std::string& bytes) {
    if (valid_utf8(bytes)) {
        text.append(bytes);
    } else {
        for (std::size_t i = 0; i < bytes.size(); ++i)
            text.append("\xef\xbf\xbd");
    }
    bytes.clear();
}

} // namespace

std::int32_t frame_count(std::size_t samples, int capacity) {
    if (capacity < 57 || capacity > 750)
        throw std::invalid_argument("Kyutai invalid frame capacity");
    const auto max_samples = static_cast<std::size_t>(capacity) * kFrameSamples;
    if (samples == 0 || samples > max_samples - kPrefixSamples - kSuffixSamples)
        throw std::invalid_argument("Kyutai audio is empty or exceeds the bundle frame capacity");
    return static_cast<std::int32_t>((samples + kPrefixSamples + kSuffixSamples) / kFrameSamples);
}

std::vector<float> prepare_audio(Span<const float> samples, int capacity) {
    frame_count(samples.size(), capacity);
    if (std::any_of(samples.begin(), samples.end(),
                    [](float value) { return !std::isfinite(value) || value < -1 || value > 1; }))
        throw std::invalid_argument("Kyutai requires finite normalized PCM");
    std::vector<float> audio(static_cast<std::size_t>(capacity) * kFrameSamples);
    // The generation schedule encodes the first silent codec frame twice.
    std::copy(samples.begin(), samples.end(), audio.begin() + kFrameSamples + kPrefixSamples);
    return audio;
}

std::array<std::int32_t, kCodebooks + 1> embedding_indices(std::int32_t token,
                                                           Span<const std::int32_t> codes) {
    if (token != kTextBos && (token < 0 || token >= kVocabulary))
        throw std::invalid_argument("Kyutai text token outside the embedding table");
    if (codes.size() != kCodebooks)
        throw std::invalid_argument("Kyutai invalid Mimi frame width");
    std::array<std::int32_t, kCodebooks + 1> ids{};
    ids[0] = token;
    for (int book = 0; book < kCodebooks; ++book) {
        if (codes[book] < 0 || codes[book] > kAudioBos)
            throw std::runtime_error("Kyutai Mimi produced an invalid audio code");
        ids[book + 1] = kVocabulary + book * (kAudioBos + 1) + codes[book];
    }
    return ids;
}

void validate_pieces(const std::vector<std::string>& pieces) {
    std::unordered_set<std::string> unique(pieces.begin(), pieces.end());
    if (pieces.size() != kVocabulary - 1 || unique.size() != pieces.size() ||
        std::any_of(pieces.begin(), pieces.end(),
                    [](const auto& piece) {
                        return piece.empty() || piece.find('\0') != std::string::npos;
                    }) ||
        pieces[0] != "<unk>" || pieces[1] != "<s>" || pieces[2] != "</s>" || pieces[3] != "<pad>")
        throw std::runtime_error("Kyutai invalid runtime vocabulary");
    constexpr auto hex = "0123456789ABCDEF";
    for (int value = 0; value < 256; ++value) {
        std::string piece = "<0x00>";
        piece[3] = hex[value >> 4];
        piece[4] = hex[value & 15];
        if (pieces[4 + value] != piece)
            throw std::runtime_error("Kyutai invalid byte fallback vocabulary");
    }
    constexpr std::string_view hex_digits = "0123456789abcdefABCDEF";
    for (std::size_t id = 260; id < pieces.size(); ++id) {
        const auto& piece = pieces[id];
        if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece.back() == '>' &&
            hex_digits.find(piece[3]) != std::string_view::npos &&
            hex_digits.find(piece[4]) != std::string_view::npos)
            throw std::runtime_error("Kyutai invalid byte fallback vocabulary");
    }
}

std::string decode(Span<const std::int32_t> tokens, const std::vector<std::string>& pieces) {
    if (pieces.size() != kVocabulary - 1)
        throw std::invalid_argument("Kyutai invalid vocabulary length");
    std::string result;
    std::string bytes;
    for (auto id : tokens) {
        if (id < 0 || id >= kVocabulary)
            throw std::invalid_argument("Kyutai invalid generated token");
        if (id < 4 || id == kVocabulary - 1)
            continue;
        if (id < 260) {
            bytes.push_back(static_cast<char>(id - 4));
            continue;
        }
        flush_bytes(result, bytes);
        std::string piece = pieces[static_cast<std::size_t>(id)];
        constexpr auto marker = "\xe2\x96\x81";
        for (std::size_t pos = 0; (pos = piece.find(marker, pos)) != std::string::npos; ++pos)
            piece.replace(pos, 3, 1, ' ');
        result.append(piece);
    }
    flush_bytes(result, bytes);
    if (!result.empty() && result.front() == ' ')
        result.erase(0, 1);
    return result;
}

} // namespace trtmc::kyutai_speech_to_text
