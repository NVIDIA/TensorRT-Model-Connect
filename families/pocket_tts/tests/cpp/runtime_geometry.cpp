/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pocket_tts/runtime/geometry.h"

#include <iostream>
#include <stdexcept>

int main() {
    using trtmc::pocket_tts::parse_geometry;
    const std::string valid =
        R"({"max_sequence_length":256,"max_audio_frames":130,"tensor_parallel_size":1})";
    const auto geometry = parse_geometry(valid);
    if (geometry.max_sequence != 256 || geometry.max_frames != 130)
        return 1;
    const std::string malformed[] = {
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
