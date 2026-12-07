/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/exaone4_5/runtime/image.h"
#include "families/exaone4_5/runtime/json.h"
#include "families/exaone4_5/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {
using namespace trtmc::exaone4_5;
using trtmc::internal::ImageFormat;
using trtmc::internal::ImageView;

std::string read(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("could not open test input");
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void check(bool value, const char* description) {
    if (!value)
        throw std::runtime_error(description);
}

void test_image() {
    const ImageConfig config{14, 2, 2, 4, 64, 3136, 802816};
    std::vector<std::uint8_t> input(112 * 140 * 3);
    input[0] = 255;
    const ImageView image{input.data(), input.size(), 112, 140, 3, ImageFormat::UInt8};
    const auto grid = image_grid(image, config);
    check(grid.height == 8 && grid.width == 10, "unexpected image grid");
    const auto output = preprocess_image(image, grid, config);
    check(output.window_ids.size() == 80, "unexpected patch count");
    check(output.window_ids.at(15) == 0 && output.window_ids.at(16) == 1,
          "unexpected boundary between neighboring attention windows");
    check(output.patches.at(0) == output.patches.at(196), "still image frames differ");
    check(output.patches.at(0) != output.patches.at(1), "source pixel order was lost");
    check(output.sin.at(0) == 0 && output.sin.at(32) == 0 && output.sin.at(48) > 0,
          "vision positions must use height and width separately");
}

void test_thin_image() {
    const ImageConfig config{14, 2, 2, 4, 64, 3136, 802816};
    const std::vector<std::uint8_t> pixels(10 * 112 * 3);
    const ImageView image{pixels.data(), pixels.size(), 10, 112, 3, ImageFormat::UInt8};
    const auto grid = image_grid(image, config);
    check(grid.height == 2 && grid.width == 14, "thin crop must resize to 28 by 196");
    check(grid.rows() / (config.merge * config.merge) == 7,
          "thin crop must yield seven image tokens");
}

void test_json_nul() {
    const auto escaped = parse_json(R"({"value":"\u0000"})", "test.json");
    check(escaped.at("value").get<std::string>() == std::string(1, '\0'),
          "escaped JSON NUL must be accepted");
    std::string malformed = "{}";
    malformed.push_back('\0');
    malformed += "{}";
    try {
        parse_json(malformed, "test.json");
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("raw NUL must not truncate the JSON input");
}

nlohmann::json minimal_tokenizer() {
    return nlohmann::json::parse(R"({
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "normalizer":{"type":"NFC"},
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","behavior":"Isolated","invert":false,"pattern":{"Regex":"."}},
            {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
        ]},
        "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true},
        "added_tokens":[]
    })");
}

void test_optional_dropout() {
    auto document = minimal_tokenizer();
    const std::vector<std::int32_t> expected{0};
    check(Tokenizer(document.dump()).encode("a", 1) == expected,
          "missing dropout must default to disabled");
    document["model"]["dropout"] = nullptr;
    check(Tokenizer(document.dump()).encode("a", 1) == expected,
          "explicit null dropout must default to disabled");
    document["model"]["dropout"] = 0.1;
    try {
        Tokenizer invalid(document.dump());
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("non-null dropout must be rejected");
}

void test_tokenizer_serialization() {
    auto document = minimal_tokenizer();
    document["model"]["vocab"] = {{"a", 0}, {"b", 1}, {"ab", 2}, {"ba", 3}};
    document["model"]["merges"] = {"a b", nlohmann::json::array({"b", "a"})};
    const auto rejects = [](const auto& input, const char* description) {
        try {
            Tokenizer invalid(input.dump());
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(description);
    };
    rejects(document, "a mixture of merge representations must be rejected");
    document["model"]["merges"] = {"a b", "b a"};
    document["version"] = "2.0";
    rejects(document, "unsupported tokenizer version must be rejected");
    document["version"] = nullptr;
    rejects(document, "null tokenizer version must be rejected");
    document["version"] = "1.0";
    check(Tokenizer(document.dump()).encode("a", 1) == std::vector<std::int32_t>{0},
          "supported tokenizer version must load");
}

void test_nfc_budget() {
    auto document = minimal_tokenizer();
    document["model"]["vocab"] = {{"Ã", 0}, {"©", 1}, {"Ã©", 2}};
    document["model"]["merges"] = {"Ã ©"};
    const Tokenizer tokenizer(document.dump());
    check(tokenizer.encode("e\u0301", 1) == std::vector<std::int32_t>{2},
          "decomposed NFC must fit the same token budget as the composed spelling");
}

void test_tokenizer_merge_priority() {
    auto document = minimal_tokenizer();
    document["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = ".+";
    document["model"]["vocab"] = {{"a", 0}, {"b", 1}, {"c", 2}, {"ab", 3}, {"bc", 4}};
    document["model"]["merges"] = {"a b", "b c", "a b"};
    check(Tokenizer(document.dump()).encode("abc", 2) == std::vector<std::int32_t>({0, 4}),
          "a repeated merge must use its last rank");
}

void test_tokenizer_vocab_and_legacy_header() {
    auto document = minimal_tokenizer();
    document["model"]["vocab"] = {{"a", 1}};
    bool rejected = false;
    try {
        Tokenizer invalid(document.dump());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "a sparse base vocabulary must be rejected");

    document["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = ".+";
    document["model"]["vocab"] = {{"a", 0}, {"b", 1}, {"ab", 2}};
    document["model"]["merges"] = {"#version: 0.2", "a b"};
    check(Tokenizer(document.dump()).encode("ab", 1) == std::vector<std::int32_t>{2},
          "a legacy version header must not be interpreted as a merge");
}

void test_byte_level_schema() {
    auto document = minimal_tokenizer();
    document["decoder"].erase("trim_offsets");
    try {
        Tokenizer invalid(document.dump());
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("incomplete ByteLevel serialization must be rejected");
}

void test_tokenizer_added_token_list() {
    auto document = minimal_tokenizer();
    for (const auto& malformed : {nlohmann::json(nullptr), nlohmann::json::object()}) {
        document["added_tokens"] = malformed;
        bool rejected = false;
        try {
            Tokenizer invalid(document.dump());
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "added tokens must be a JSON list");
    }
}

void test_tokenizer_required_matching_flags() {
    auto document = minimal_tokenizer();
    const auto rejects = [](const auto& malformed) {
        try {
            Tokenizer invalid(malformed.dump());
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("missing matching flag must be rejected");
    };
    document["added_tokens"].push_back({
        {"id", 1},
        {"content", "marker"},
        {"single_word", false},
        {"lstrip", false},
        {"rstrip", false},
        {"normalized", false},
        {"special", true},
    });
    for (const char* key : {"single_word", "lstrip", "rstrip", "normalized", "special"}) {
        auto malformed = document;
        malformed["added_tokens"][0].erase(key);
        rejects(malformed);
    }
    document["pre_tokenizer"]["pretokenizers"][0].erase("invert");
    rejects(document);
}

void test_tokenizer_input_limits() {
    auto document = minimal_tokenizer();
    document["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = ".+";
    const Tokenizer tokenizer(document.dump());
    const auto rejects = [&](std::string_view text, const char* diagnostic) {
        try {
            tokenizer.encode(text, 1);
        } catch (const std::invalid_argument& error) {
            check(std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
                  "unexpected tokenizer rejection");
            return;
        }
        throw std::runtime_error("invalid tokenizer input must be rejected");
    };
    rejects("\xE2\x82", "UTF-8");
    rejects("\xC0\xAF", "UTF-8");
    rejects("aaaaaaaa", "piece exceeds its byte budget");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            test_image();
            test_thin_image();
            test_json_nul();
            test_optional_dropout();
            test_tokenizer_serialization();
            test_nfc_budget();
            test_tokenizer_merge_priority();
            test_tokenizer_input_limits();
            test_byte_level_schema();
            test_tokenizer_added_token_list();
            test_tokenizer_required_matching_flags();
            test_tokenizer_vocab_and_legacy_header();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "tokenize") {
            Tokenizer tokenizer(read(argv[2]));
            const auto ids = tokenizer.encode(read(argv[3]), 8192);
            std::cout << nlohmann::json({{"ids", ids}, {"decoded", tokenizer.decode(ids)}}).dump()
                      << '\n';
            return 0;
        }
        if (argc == 6 && std::string_view(argv[1]) == "image") {
            const ImageConfig config{14, 2, 2, 4, 64, 3136, 802816};
            const auto bytes = read(argv[2]);
            const auto height = static_cast<std::uint32_t>(std::stoul(argv[3]));
            const auto width = static_cast<std::uint32_t>(std::stoul(argv[4]));
            const ImageView input{bytes.data(), bytes.size(), height, width, 3, ImageFormat::UInt8};
            const auto grid = image_grid(input, config);
            const auto output = preprocess_image(input, grid, config);
            std::ofstream patches(argv[5], std::ios::binary);
            patches.write(reinterpret_cast<const char*>(output.patches.data()),
                          output.patches.size() * sizeof(std::uint16_t));
            if (!patches)
                throw std::runtime_error("could not write test patches");
            std::cout << nlohmann::json({{"grid", {1, grid.height, grid.width}}}).dump() << '\n';
            return 0;
        }
        throw std::invalid_argument(
            "expected tokenize TOKENIZER TEXT or image RGB HEIGHT WIDTH PATCHES");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
