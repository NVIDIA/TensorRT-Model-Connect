/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++ SDK consumer for the family-owned end-to-end test.
 *
 *   BUNDLE RUNTIME_ROOT MAX_NEW_TOKENS PROMPT AUDIO.f32
 *
 * AUDIO.f32 holds 16 kHz mono float32 samples. Runs the request twice on one
 * loaded model (the results must be identical) and prints one JSON line with the
 * generated text and token ids.
 */
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <trtmc/language.hpp>
#include <vector>

namespace {
void json_string(std::string_view value) {
    std::cout << '"';
    for (const unsigned char byte : value) {
        if (byte == '"' || byte == '\\')
            std::cout << '\\' << static_cast<char>(byte);
        else if (byte < 32)
            std::cout << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                      << static_cast<unsigned>(byte) << std::dec << std::setfill(' ');
        else
            std::cout << static_cast<char>(byte);
    }
    std::cout << '"';
}

std::vector<float> read_samples(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
    if (!input.good() && !input.eof())
        throw std::runtime_error("failed to read " + path);
    if (bytes.empty() || bytes.size() % sizeof(float) != 0)
        throw std::runtime_error(path + " does not hold float32 samples");
    std::vector<float> samples(bytes.size() / sizeof(float));
    std::memcpy(samples.data(), bytes.data(), bytes.size());
    return samples;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT MAX_NEW_TOKENS PROMPT AUDIO.f32\n";
        return 2;
    }
    try {
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::AudioTextToText>();
        const auto samples = read_samples(argv[5]);
        std::vector<trtmc::AudioTextPart> parts;
        parts.emplace_back(trtmc::TextPart{argv[4]});
        parts.emplace_back(trtmc::AudioView{{samples.data(), samples.size()}, 16000U, 1U});
        trtmc::Config config;
        config.add("max_new_tokens", static_cast<std::int64_t>(std::stoll(argv[3])));
        const auto request = trtmc::AudioTextToTextRequest::from_parts(std::move(parts));
        const auto result = task.run(request, config);
        // A second greedy request on the same loaded model must not see state of the first.
        const auto again = task.run(request, config);
        const auto first_ids = result.token_ids();
        const auto second_ids = again.token_ids();
        if (again.text() != result.text() ||
            !std::equal(first_ids.begin(), first_ids.end(), second_ids.begin(), second_ids.end()))
            throw std::runtime_error("a repeated request on the same model gave another result");
        std::cout << "{\"task\":\"audio_text_to_text\",\"text\":";
        json_string(result.text());
        std::cout << ",\"token_ids\":[";
        const auto ids = result.token_ids();
        for (std::size_t i = 0; i < ids.size(); ++i)
            std::cout << (i ? "," : "") << ids[i];
        std::cout << "]}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write the result");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
