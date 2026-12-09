/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pocket_tts/runtime/geometry.h"

#include <iostream>
#include <stdexcept>

int main() {
    using trtmc::pocket_tts::parse_geometry;
    using trtmc::pocket_tts::requested_frames_for_words;
    const std::string valid =
        R"({"max_sequence_length":256,"max_audio_frames":130,"tensor_parallel_size":1})";
    const auto geometry = parse_geometry(valid);
    if (geometry.max_sequence != 256 || geometry.max_frames != 130)
        return 1;
    const auto minimum = parse_geometry(
        R"({"max_sequence_length":164,"max_audio_frames":38,"tensor_parallel_size":1})");
    constexpr auto one_word_prompt_length = trtmc::pocket_tts::kVoiceFrames + 2 + 1;
    const auto frame_budget =
        std::min(minimum.max_frames, minimum.max_sequence - one_word_prompt_length + 1);
    if (frame_budget != requested_frames_for_words(1))
        return 1;
    const std::string malformed[] = {
        R"({"max_sequence_length":128,"max_audio_frames":2,"tensor_parallel_size":1})",
        R"({"max_sequence_length":131,"max_audio_frames":5,"tensor_parallel_size":1})",
        R"({"max_sequence_length":163,"max_audio_frames":37,"tensor_parallel_size":1})",
        R"({"max_sequence_length":128,"max_sequence_length":256,"max_audio_frames":130,"tensor_parallel_size":1})",
        valid + std::string("\0", 1) + "suffix",
        R"({"max_sequence_length":256,"max_audio_frames":130,"tensor_parallel_size":1,"unused":true})",
        R"({"max_sequence_length":true,"max_audio_frames":130,"tensor_parallel_size":1})",
        R"({"max_sequence_length":256,"max_audio_frames":129,"tensor_parallel_size":1})",
    };
    for (const auto& document : malformed) {
        try {
            (void)parse_geometry(document);
            std::cerr << "Accepted malformed runtime geometry\n";
            return 1;
        } catch (const std::exception&) {
        }
    }
}
