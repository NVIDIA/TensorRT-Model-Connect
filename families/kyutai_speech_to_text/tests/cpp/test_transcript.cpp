/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kyutai_speech_to_text/runtime/transcript.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace {

void check(bool value) {
    if (!value)
        throw std::runtime_error("Kyutai host contract failed");
}

template <typename F>
void rejects(F function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Kyutai host contract accepted invalid input");
}

} // namespace

int main() {
    using namespace trtmc::kyutai_speech_to_text;
    const float samples[] = {0.25f, -0.5f};
    const auto audio = prepare_audio(samples, 57);
    check(audio.front() == 0 && audio[25919] == 0 && audio[25920] == 0.25f &&
          audio[25921] == -0.5f && audio[25922] == 0 && audio.back() == 0);
    check(frame_count(2, 57) == 56 && frame_count(1440, 57) == 57);
    rejects([] { frame_count(1441, 57); });
    rejects([] { frame_count(std::numeric_limits<std::size_t>::max(), 57); });
    rejects([] {
        const float invalid[] = {std::numeric_limits<float>::quiet_NaN()};
        prepare_audio(invalid, 57);
    });
    rejects([] {
        const float invalid[] = {2.0f};
        prepare_audio(invalid, 57);
    });

    std::array<std::int32_t, kCodebooks> codes{};
    codes.fill(kAudioBos);
    const auto ids = embedding_indices(kTextBos, {codes.data(), codes.size()});
    check(ids[0] == 48000 && ids[1] == 6049 && ids.back() == 69568);

    std::vector<std::string> vocabulary{"<unk>", "<s>", "</s>", "<pad>"};
    constexpr auto hex = "0123456789ABCDEF";
    for (int value = 0; value < 256; ++value) {
        std::string piece = "<0x00>";
        piece[3] = hex[value >> 4];
        piece[4] = hex[value & 15];
        vocabulary.push_back(piece);
    }
    for (int id = 260; id < kVocabulary - 1; ++id)
        vocabulary.push_back("token_" + std::to_string(id));
    validate_pieces(vocabulary);
    vocabulary.back() = "<0xaf>";
    bool rejected = false;
    try {
        validate_pieces(vocabulary);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("byte fallback") != std::string::npos;
    }
    check(rejected);

    std::vector<std::string> pieces(kVocabulary - 1);
    pieces[260] = "\xe2\x96\x81 Hello";
    pieces[261] = "\xe2\x96\x81world!";
    const std::array<std::int32_t, 6> words{3, 260, 199, 173, 4000, 261};
    check(decode({words.data(), words.size()}, pieces) == " Hello\xc3\xa9 world!");
    const std::array<std::int32_t, 3> malformed{0x20 + 4, 0xed + 4, 0xa0 + 4};
    check(decode({malformed.data(), malformed.size()}, pieces) ==
          "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
}
