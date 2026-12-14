/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/musicflamingo/runtime/wav.h"
#include "trtmc/language.hpp"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("expected BUNDLE RUNTIME_ROOT WAV PROMPT MAX_NEW_TOKENS");
        const auto pcm = trtmc::musicflamingo::read_pcm16_wav(argv[3]);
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
