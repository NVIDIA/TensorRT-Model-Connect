/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/owlvit/runtime/pipeline.h"
#include "families/owlvit/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc == 1) {
        const std::string raw =
            R"({"model":{"type":"BPE","vocab":{"a</w>":0,"b</w>":1},"merges":[],"end_of_word_suffix":"</w>"},"decoder":{"type":"ByteLevel"}})";
        auto tokenizer = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), false);
        if (tokenizer->decode({0, 1}) != "a</w>b</w>")
            return 1;
        auto clip = nlohmann::json::parse(raw);
        clip["pre_tokenizer"] = {
            {"type", "Sequence"},
            {"pretokenizers",
             {{{"type", "Split"},
               {"pattern", {{"Regex", R"(<\|startoftext\|>|<\|endoftext\|>|\p{L}+|\p{N}+)"}}},
               {"behavior", "Removed"},
               {"invert", true}}}}};
        const auto clip_raw = clip.dump();
        tokenizer = trtmc::CreateBpeTokenizer(clip_raw.data(), clip_raw.size(), false);
        if (tokenizer->decode({0, 1}) != "a b")
            return 1;
        if (!trtmc::split_owlvit_phrases("\xe2\x80\x83").empty())
            return 1;
        const auto labels = trtmc::split_owlvit_phrases("\xe2\x80\x83"
                                                        "cat"
                                                        "\xe2\x80\x83");
        if (labels != std::vector<std::string>{"\xe2\x80\x83"
                                               "cat"
                                               "\xe2\x80\x83"})
            return 1;
        std::string many_phrases;
        for (std::size_t i = 0; i < 64; ++i)
            many_phrases += "..cat. \t.";
        if (trtmc::split_owlvit_phrases(many_phrases).size() != 64)
            return 1;
        const auto rejected = [](std::string_view prompt, const char* diagnostic) {
            try {
                trtmc::split_owlvit_phrases(prompt);
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find(diagnostic) != std::string::npos;
            }
            return false;
        };
        if (!rejected(many_phrases + "cat", "64-phrase"))
            return 1;
        std::string max_bytes(65536, 'a');
        if (trtmc::split_owlvit_phrases(max_bytes) != std::vector<std::string>{max_bytes})
            return 1;
        max_bytes += 'a';
        if (!rejected(max_bytes, "65536-byte"))
            return 1;
        return 0;
    }
    if (argc != 2 && argc != 3)
        return 2;
    std::ifstream file(argv[1]);
    const std::string data((std::istreambuf_iterator<char>(file)), {});
    const auto tokenizer = trtmc::CreateBpeTokenizer(data.data(), data.size(), argc == 3);
    nlohmann::json input;
    std::cin >> input;
    auto output = nlohmann::json::array();
    for (const auto& text : input)
        output.push_back(tokenizer->encode(text.get<std::string>()));
    std::cout << output.dump() << '\n';
}
