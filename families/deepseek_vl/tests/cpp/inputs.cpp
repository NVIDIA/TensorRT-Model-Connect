/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl/runtime/image.h"
#include "families/deepseek_vl/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

std::string read(const char* file) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
        throw std::runtime_error(std::string("Could not open ") + file);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "Expected tokenizer JSON, request JSON, RGB bytes and pixel output");
        const auto request = nlohmann::json::parse(read(argv[2]));
        trtmc::deepseek_vl::Tokenizer tokenizer(read(argv[1]));
        auto tokens = nlohmann::json::array();
        for (const auto& question : request.at("questions"))
            tokens.push_back(tokenizer.prompt(question.get<std::string>(), 2048));
        auto texts = nlohmann::json::array();
        for (const auto& ids : request.at("decode"))
            texts.push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));

        const auto rgb = read(argv[3]);
        const auto pixels = trtmc::deepseek_vl::preprocess({
            rgb.data(),
            rgb.size(),
            request.at("height"),
            request.at("width"),
            3,
            trtmc::internal::ImageFormat::UInt8,
        });
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(float));
        if (!output)
            throw std::runtime_error("Could not write native pixels");
        std::cout << nlohmann::json({{"prompts", tokens}, {"decoded", texts}}).dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
