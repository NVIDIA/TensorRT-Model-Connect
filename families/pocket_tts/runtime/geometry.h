/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string_view>

namespace trtmc::pocket_tts {

inline constexpr std::int64_t kWidth = 1024;
inline constexpr std::int64_t kLatentWidth = 32;
inline constexpr std::int64_t kVoiceFrames = 125;
inline constexpr std::int64_t kShortEosTailFrames = 5;

constexpr std::int64_t requested_frames_for_words(std::int64_t words) {
    return (words + 2) * 25 / 2;
}

// A two-piece, one-word prompt can spend its full budget even without EOS.
inline constexpr std::int64_t kMinSequence = kVoiceFrames + 2 + requested_frames_for_words(1);
inline constexpr std::int64_t kVocabulary = 4000;
inline constexpr std::int64_t kSamplesPerFrame = 1920;

struct Geometry {
    std::int64_t max_sequence, max_frames;
};

constexpr std::int64_t eos_tail_frames(std::int64_t words) {
    return words <= 4 ? kShortEosTailFrames : 3;
}

inline std::int64_t prompt_frame_budget(Geometry geometry, std::int64_t tokens,
                                        std::int64_t words) {
    const auto frames = std::min({requested_frames_for_words(words), geometry.max_frames,
                                  geometry.max_sequence - kVoiceFrames - tokens});
    if (frames < eos_tail_frames(words))
        throw std::invalid_argument("Pocket TTS prompt cannot fit the EOS tail in this bundle");
    return frames;
}

inline Geometry parse_geometry(std::string_view bytes) {
    if (bytes.find('\0') != std::string_view::npos)
        throw std::runtime_error("Pocket TTS runtime geometry contains a NUL byte");

    std::set<std::string> keys;
    const auto unique = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& value) {
        if (event == nlohmann::json::parse_event_t::key &&
            !keys.insert(value.get<std::string>()).second)
            throw std::runtime_error("Pocket TTS runtime geometry contains a duplicate key");
        return true;
    };
    const auto metadata = nlohmann::json::parse(bytes.begin(), bytes.end(), unique);
    if (!metadata.is_object() || metadata.size() != 3)
        throw std::runtime_error("Pocket TTS runtime geometry requires exactly three fields");

    const auto dimension = [&](const char* name, std::uint64_t min, std::uint64_t max) {
        const auto& value = metadata.at(name);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() < min ||
            value.get<std::uint64_t>() > max)
            throw std::runtime_error(std::string("Pocket TTS invalid bundle dimension: ") + name);
        return value.get<std::int64_t>();
    };
    dimension("tensor_parallel_size", 1, 1);
    const auto sequence = dimension("max_sequence_length", kMinSequence, 1024);
    const auto frames = dimension("max_audio_frames", 1, 256);
    if (frames != std::min<std::int64_t>(256, sequence - kVoiceFrames - 1))
        throw std::runtime_error("Pocket TTS invalid runtime geometry");
    return {sequence, frames};
}

} // namespace trtmc::pocket_tts
