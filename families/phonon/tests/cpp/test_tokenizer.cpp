/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/phonon/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

using trtmc::phonon::Tokenizer;

static nlohmann::json vocabulary() {
    nlohmann::json vocab = nlohmann::json::array({{"<unk>", 0.0},
                                                  {"▁", -1.0},
                                                  {"Hello", -1.0},
                                                  {".", -1.0},
                                                  {"orld", -1.0},
                                                  {"<0x77>", -10.0},
                                                  {"<unused>", -100.0},
                                                  {"<0xE2>", -10.0},
                                                  {"<0x96>", -10.0},
                                                  {"<0x81>", -10.0},
                                                  {"<unused_word>", -100.0}});
    while (vocab.size() < 4000)
        vocab.push_back({"<unused_" + std::to_string(vocab.size()) + ">", -100.0});
    return {
        {"model", {{"type", "Unigram"}, {"unk_id", 0}, {"byte_fallback", true}, {"vocab", vocab}}}};
}

static void expect_encoding(const nlohmann::json& doc, std::string_view text,
                            const std::vector<std::int32_t>& expected) {
    if (Tokenizer(doc.dump()).encode(text) != expected)
        throw std::runtime_error("Unigram byte-fallback encoding regression");
}

static void expect_rejection(const nlohmann::json& doc, std::string_view text) {
    try {
        Tokenizer(doc.dump()).encode(text);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("unsupported encoding was accepted");
}

static void test_byte_fallback() {
    auto doc = vocabulary();
    expect_encoding(doc, "Hello.", {1, 2, 3});
    expect_encoding(doc, "Hello world.", {1, 2, 1, 5, 4, 3});
    expect_encoding(doc, "  hello   world ", {1, 2, 1, 5, 4, 3});
    expect_encoding(doc, "Hello wworld.", {1, 2, 1, 5, 5, 4, 3});
    expect_encoding(doc, "Hello world. world.", {1, 2, 1, 5, 4, 3, 1, 5, 4, 3});
    expect_rejection(doc, "h\xc3\xa9llo");
    expect_rejection(doc, "hello; world");
    expect_rejection(doc, "hello\x01");

    doc["model"]["vocab"][10] = {"world", -100.0};
    doc["model"]["vocab"][4][1] = 20.0;
    expect_encoding(doc, "Hello world.", {1, 2, 1, 5, 4, 3});
    doc["model"]["vocab"][4][1] = 0.0;
    expect_encoding(doc, "Hello world.", {1, 2, 1, 10, 3});

    doc = vocabulary();
    doc["model"]["vocab"][6] = {"w", -20.0};
    doc["model"]["vocab"][5][1] = 100.0;
    expect_encoding(doc, "Hello world.", {1, 2, 1, 6, 4, 3});

    doc = vocabulary();
    doc["model"]["vocab"][1][0] = "<unused_marker>";
    expect_encoding(doc, "Hello world.", {7, 8, 9, 2, 7, 8, 9, 5, 4, 3});

    doc = vocabulary();
    doc["model"]["byte_fallback"] = false;
    doc["model"]["vocab"][10][0] = "<unused_word>";
    expect_encoding(doc, "Hello.", {1, 2, 3});
    expect_rejection(doc, "Hello world.");
    doc["model"]["byte_fallback"] = true;
    doc["model"]["vocab"][5][0] = "<unused_byte>";
    expect_rejection(doc, "Hello world.");
}

int main(int argc, char** argv) {
    using trtmc::phonon::Tokenizer;
    test_byte_fallback();
    if (Tokenizer::prepare("  hello   world ") != "Hello world.")
        throw std::runtime_error("text preparation regression");
    for (const auto* text : {"", "   ", "hello; world", "h\xc3\xa9llo"}) {
        bool rejected = false;
        try {
            Tokenizer::prepare(text);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("invalid text was accepted");
    }
    if (argc == 3) {
        std::ifstream file(argv[1]);
        std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        for (auto id : Tokenizer(data).encode(argv[2]))
            std::cout << id << ' ';
        std::cout << '\n';
    }
}
