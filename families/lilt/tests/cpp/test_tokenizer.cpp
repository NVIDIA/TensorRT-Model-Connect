/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lilt/runtime/document.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) try {
    using nlohmann::json;
    using namespace trtmc;
    if (argc != 3)
        throw std::invalid_argument("Expected a tokenizer path and vocabulary size");
    std::ifstream tokenizer_file(argv[1], std::ios::binary);
    if (!tokenizer_file)
        throw std::runtime_error("Could not open tokenizer");
    const std::string contents{std::istreambuf_iterator<char>(tokenizer_file), {}};
    const lilt::Tokenizer tokenizer(contents, std::stoi(argv[2]));

    json input;
    std::cin >> input;
    internal::ImageView image{};
    image.width = input.at("width");
    image.height = input.at("height");
    std::vector<internal::DocumentWordView> words;
    for (const auto& word : input.at("words")) {
        const auto& box = word.at("box");
        words.push_back({word.at("text").get_ref<const std::string&>(),
                         {box.at(0), box.at(1), box.at(2), box.at(3)}});
    }
    const std::string malformed("\xC3", 1);
    if (input.value("malformed_utf8", false))
        words.at(0).text = malformed;
    const auto encoded =
        lilt::encode_document(tokenizer, {image, {words.data(), words.size()}}, input.at("length"));
    auto mapping = json::array();
    for (const auto& token : encoded.tokens)
        mapping.push_back(token.word_index);
    std::cout << json{{"ids", encoded.ids},
                      {"mask", encoded.mask},
                      {"positions", encoded.positions},
                      {"layout", encoded.layout},
                      {"word_indices", mapping}}
                     .dump()
              << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
