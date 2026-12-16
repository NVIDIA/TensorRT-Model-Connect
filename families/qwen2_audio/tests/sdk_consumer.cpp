/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/language.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

std::uint32_t little_endian(const unsigned char* bytes, unsigned size) {
    std::uint32_t value = 0;
    for (unsigned i = 0; i < size; ++i)
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    return value;
}

std::vector<float> read_fixture(const char* path) {
    // Family fixtures use the canonical RIFF layout written by Python's wave module.
    std::ifstream file(path, std::ios::binary);
    std::array<unsigned char, 44> header{};
    const auto tag = [&](std::size_t offset) {
        return std::string_view(reinterpret_cast<const char*>(header.data() + offset), 4);
    };
    if (!file.read(reinterpret_cast<char*>(header.data()), header.size()) || tag(0) != "RIFF" ||
        tag(8) != "WAVE" || tag(12) != "fmt " || little_endian(header.data() + 16, 4) != 16 ||
        little_endian(header.data() + 20, 2) != 1 || little_endian(header.data() + 22, 2) != 1 ||
        little_endian(header.data() + 24, 4) != 16000 ||
        little_endian(header.data() + 34, 2) != 16 || tag(36) != "data")
        throw std::invalid_argument("expected a 16 kHz mono PCM16 WAV fixture");
    const auto length = little_endian(header.data() + 40, 4);
    if (length == 0 || length > 960000 || length % 2 ||
        little_endian(header.data() + 4, 4) != 36 + length)
        throw std::invalid_argument("WAV fixture has invalid data size");
    std::vector<unsigned char> bytes(length);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
        file.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("WAV fixture data does not match its header");
    std::vector<float> result(length / 2);
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto bits = little_endian(bytes.data() + 2 * i, 2);
        const auto signed_sample = static_cast<std::int32_t>(bits) - (bits > 32767 ? 65536 : 0);
        result[i] = static_cast<float>(signed_sample) / 32768.0F;
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("expected BUNDLE RUNTIME_ROOT WAV PROMPT MAX_NEW_TOKENS");
        const auto pcm = read_fixture(argv[3]);
        trtmc::LoadOptions options{};
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const trtmc::AudioView audio{{pcm.data(), pcm.size()}, 16000, 1};
        const trtmc::TextPart text{argv[4]};
        const trtmc::Config config{{"max_new_tokens", std::stoll(argv[5])}};
        const auto result = model.task<trtmc::AudioTextToText>().run(
            trtmc::AudioTextToTextRequest::from_parts({audio, text}), config);
        const auto ids = result.token_ids();
        const nlohmann::json json{{"text", std::string(result.text())},
                                  {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}};
        std::cout << json.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
