/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++ SDK call of speech_transcription: prints {"text", "token_ids"} as one JSON line.
// Usage: consumer BUNDLE RUNTIME_ROOT PCM_F32
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/audio.hpp>
#include <vector>

namespace {

std::string escape(std::string_view text) {
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (const char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 0x20) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: consumer BUNDLE RUNTIME_ROOT PCM_F32\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
        const auto bytes = input.tellg();
        if (!input || bytes <= 0 || bytes > 1332000L * static_cast<long>(sizeof(float)) ||
            bytes % sizeof(float) != 0)
            throw std::invalid_argument("input must be nonempty float32 PCM");
        std::vector<float> pcm(static_cast<std::size_t>(bytes) / sizeof(float));
        input.seekg(0);
        input.read(reinterpret_cast<char*>(pcm.data()), bytes);
        if (!input)
            throw std::runtime_error("incomplete PCM input");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::SpeechTranscription>();
        trtmc::SpeechTranscriptionRequest request{{{pcm.data(), pcm.size()}, 24000, 1}, {}};
        const auto result = task.run(request);
        std::cout << "{\"text\":\"" << escape(result.text()) << "\",\"token_ids\":[";
        const auto ids = result.token_ids();
        for (std::size_t index = 0; index < ids.size(); ++index)
            std::cout << (index ? "," : "") << ids[index];
        std::cout << "]}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
