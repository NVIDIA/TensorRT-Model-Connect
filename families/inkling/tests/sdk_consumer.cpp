/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <trtmc/language.hpp>
#include <vector>

template <class T>
std::vector<T> load(const char* path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(stream.tellg());
    if (size <= 0 || size % sizeof(T) != 0)
        throw std::invalid_argument("invalid Inkling test fixture");
    std::vector<T> values(size / sizeof(T));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(values.data()), size))
        throw std::runtime_error("truncated Inkling test input");
    return values;
}

int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    try {
        const auto image = load<std::uint8_t>(argv[3]);
        const auto audio = load<float>(argv[4]);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::ImageAudioTextToText>();
        auto input = trtmc::ImageAudioTextToTextRequest::from_parts({
            trtmc::ImageInput({image.data(), image.size()}, 80U, 120U),
            trtmc::AudioView{{audio.data(), audio.size()}, 16000U, 1U},
            trtmc::TextPart{argv[5]},
        });
        const auto result =
            task.run(input, {{"max_new_tokens", static_cast<std::int64_t>(std::stoll(argv[6]))}});
        auto ids = result.token_ids();
        std::cout << nlohmann::json(
                         {
                             {"text", std::string(result.text())},
                             {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
                         })
                         .dump()
                  << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
