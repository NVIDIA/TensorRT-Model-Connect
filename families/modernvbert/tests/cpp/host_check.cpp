/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/modernvbert/runtime/json.h"
#include "families/modernvbert/runtime/preprocess.h"
#include "families/modernvbert/runtime/tokenizer.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

void expect_rejected(const std::string& serialized, std::string_view expected) {
    try {
        (void)trtmc::modernvbert::Tokenizer(serialized);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find(expected) == std::string_view::npos)
            throw;
        return;
    }
    throw std::runtime_error("ModernVBERT accepted an invalid tokenizer document");
}

void check_request_limits(const trtmc::modernvbert::Tokenizer& tokenizer) {
    using namespace trtmc::modernvbert;
    try {
        (void)tile_image({}, 8193, 4096);
        throw std::runtime_error("The image pixel limit was not enforced");
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("decoded pixel limit") == std::string_view::npos)
            throw;
    }
    try {
        (void)tokenizer.encode(std::string(kMaxTokenizerInputBytes + 1, 'a'), 1536);
        throw std::runtime_error("The tokenizer input byte limit was not enforced");
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("maximum byte length") == std::string_view::npos)
            throw;
    }
}

void check_tokenizer_validation(const std::string& tokenizer_json) {
    expect_rejected(tokenizer_json + std::string(1, '\0') + "trailing text", "raw NUL");
    auto doc = trtmc::modernvbert::parse_object(tokenizer_json);
    auto cross_reference = doc;
    cross_reference.at("added_tokens").at(0).at("id") = 17;
    expect_rejected(cross_reference.dump(), "vocabulary ID");
    auto bad_content = doc;
    bad_content.at("added_tokens").at(0).at("content") = "invalid-added-token";
    expect_rejected(bad_content.dump(), "vocabulary ID");

    auto& added = doc.at("added_tokens");
    const auto set_spelling = [&](int id, const char* spelling, bool normalized) {
        const auto found = std::find_if(added.begin(), added.end(),
                                        [id](const auto& item) { return item.at("id") == id; });
        if (found == added.end())
            throw std::runtime_error("Missing tokenizer regression fixture token");
        found->at("content") = spelling;
        found->at("normalized") = normalized;
    };
    set_spelling(50285, u8"cafe\u0301", true);
    set_spelling(50286, u8"re\u0301sume\u0301", false);
    const trtmc::modernvbert::Tokenizer normalized(doc.dump());
    const std::vector<std::int32_t> cafe{50281, 50285, 50282};
    const std::vector<std::int32_t> raw{50281, 50286, 50282};
    if (normalized.encode(u8"caf\u00e9", 16) != cafe ||
        normalized.encode(u8"cafe\u0301", 16) != cafe ||
        normalized.encode(u8"re\u0301sume\u0301", 16) != raw ||
        normalized.encode(u8"r\u00e9sum\u00e9", 16) == raw)
        throw std::runtime_error("ModernVBERT NFC matching changed the added-token contract");
    set_spelling(50286, u8"caf\u00e9", true);
    expect_rejected(doc.dump(), "NFC match key");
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
        check_request_limits(tokenizer);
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
