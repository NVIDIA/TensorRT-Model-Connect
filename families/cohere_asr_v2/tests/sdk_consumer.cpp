/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++ SDK consumer for Cohere ASR v2 speech_transcription E2E.
// Usage: consumer BUNDLE RUNTIME_ROOT PCM_F32 MAX_OUTPUT_TOKENS TRANSCRIPT_MODE [SOURCE_LANG]

#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/audio.hpp>
#include <vector>

namespace {

std::string escape_json(std::string_view text) {
    static const char* kHex = "0123456789abcdef";
    std::string out;
    for (const char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 0x20) {
            out += "\\u00";
            out += kHex[c >> 4];
            out += kHex[c & 15];
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT PCM_F32 MAX_OUTPUT_TOKENS TRANSCRIPT_MODE "
                     "[SOURCE_LANG]\n";
        return 2;
    }
    try {
        std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
        const auto bytes = input.tellg();
        if (!input || bytes <= 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0)
            throw std::invalid_argument("input must be non-empty float32 PCM");
        std::vector<float> pcm(static_cast<std::size_t>(bytes) / sizeof(float));
        input.seekg(0);
        input.read(reinterpret_cast<char*>(pcm.data()), bytes);
        if (!input)
            throw std::runtime_error("incomplete PCM input");

        const std::int64_t max_tokens = std::stoll(argv[4]);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::SpeechTranscription>();

        std::optional<std::string> lang;
        if (argc == 7)
            lang = std::string(argv[6]);
        trtmc::SpeechTranscriptionRequest request{{{pcm.data(), pcm.size()}, 16000, 1}, lang};

        trtmc::Config config;
        config.add("max_output_tokens", max_tokens);
        config.add("transcript_mode", std::string(argv[5]));

        const auto result = task.run(request, config);
        std::cout << "{\"text\":\"" << escape_json(result.text()) << "\",\"token_ids\":[";
        const auto ids = result.token_ids();
        for (std::size_t i = 0; i < ids.size(); ++i)
            std::cout << (i ? "," : "") << ids[i];
        std::cout << "]}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
