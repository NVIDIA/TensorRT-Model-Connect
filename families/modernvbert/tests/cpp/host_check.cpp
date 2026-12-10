/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/modernvbert/runtime/json.h"
#include "families/modernvbert/runtime/preprocess.h"
#include "families/modernvbert/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

void expect_rejected(const std::string& serialized) {
    try {
        (void)trtmc::modernvbert::Tokenizer(serialized);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("ModernVBERT accepted an invalid tokenizer document");
}

void check_tokenizer_validation(const std::string& tokenizer_json) {
    expect_rejected(tokenizer_json + std::string(1, '\0') + "trailing text");
    auto doc = trtmc::modernvbert::parse_object(tokenizer_json);
    auto cross_reference = doc;
    cross_reference.at("added_tokens").at(0).at("id") = 17;
    expect_rejected(cross_reference.dump());
    doc.at("added_tokens").at(0).at("content") = "invalid-added-token";
    expect_rejected(doc.dump());
}

} // namespace

int main() {
    using namespace trtmc::modernvbert;
    nlohmann::json input;
    std::cin >> input;
    std::ifstream tokenizer_stream(input.at("tokenizer").get<std::string>());
    if (!tokenizer_stream)
        throw std::runtime_error("Missing tokenizer JSON");
    const std::string tokenizer_json((std::istreambuf_iterator<char>(tokenizer_stream)), {});
    const Tokenizer tokenizer(tokenizer_json);
    if (input.value("check_invalid_inputs", false)) {
        check_tokenizer_validation(tokenizer_json);
        std::cout << "true\n";
        return 0;
    }
    if (input.contains("texts")) {
        auto rows = nlohmann::json::array();
        for (const auto& item : input.at("texts"))
            rows.push_back(tokenizer.encode(item.get<std::string>(), 1536));
        std::cout << rows.dump() << '\n';
        return 0;
    }
    const auto width = input.at("width").get<int32_t>();
    const auto height = input.at("height").get<int32_t>();
    if (width < 1 || height < 1 || width > 4096 || height > 4096)
        throw std::invalid_argument("Invalid host-test image dimensions");
    std::vector<float> pixels(static_cast<std::size_t>(width) * height * 3U);
    std::ifstream source(input.at("source").get<std::string>(), std::ios::binary);
    source.read(reinterpret_cast<char*>(pixels.data()),
                static_cast<std::streamsize>(pixels.size() * sizeof(float)));
    if (!source)
        throw std::runtime_error("Missing or truncated host-test input");
    const auto tiled = tile_image({pixels.data(), pixels.size()}, height, width);
    std::ofstream output(input.at("output").get<std::string>(), std::ios::binary);
    for (const auto& tile : tiled.views)
        output.write(reinterpret_cast<const char*>(tile.data()),
                     static_cast<std::streamsize>(tile.size() * sizeof(float)));
    if (!output)
        throw std::runtime_error("Could not write host-test output");
    const auto prompt = "User:" + image_prompt(tiled.rows, tiled.columns, 64) +
                        input.at("caption").get<std::string>() + "<end_of_utterance>\nAssistant:";
    std::cout << nlohmann::json{{"ids", tokenizer.encode(prompt, 1536)},
                                {"tiles", tiled.views.size()}}
                     .dump()
              << '\n';
}
