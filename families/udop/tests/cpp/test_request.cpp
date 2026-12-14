/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/request.h"

#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

using namespace trtmc::udop;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void invalid_box(const Tokenizer& tokenizer, std::string_view json) {
    try {
        (void)encode_document(tokenizer, "Q", json);
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find("box") != std::string_view::npos,
                "invalid OCR coordinates were rejected for an unrelated reason");
        return;
    }
    throw std::runtime_error("invalid OCR coordinates were accepted");
}

void invalid_tokenizer(const nlohmann::json& spec, std::string_view expected) {
    try {
        (void)Tokenizer(spec.dump());
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find(expected) != std::string_view::npos,
                "invalid tokenizer was rejected for an unrelated reason");
        return;
    }
    throw std::runtime_error("invalid tokenizer was accepted");
}

int main() {
    try {
        auto spec = nlohmann::json::parse(R"({
            "version":"1.0", "truncation":null, "padding":null, "normalizer":null,
            "model": {"type": "Unigram", "unk_id": 2, "byte_fallback": false,
                      "vocab": [["<pad>",0],["</s>",0],["<unk>",0],["▁",-2],
                                ["▁Q",-1],["▁DATE:",-1],["▁é",-1],
                                ["▁a",-1],["b",-0.99999999],["▁ab",-2]]},
            "added_tokens": [
                {"id":0,"content":"<pad>","special":true},
                {"id":1,"content":"</s>","special":true},
                {"id":2,"content":"<unk>","special":true}
            ],
            "decoder":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
            "post_processor":{
                "type":"TemplateProcessing",
                "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
                "pair":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}},
                        {"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
                "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}
            }
        })");
        spec["pre_tokenizer"] = {
            {"type", "Sequence"},
            {"pretokenizers",
             nlohmann::json::array({{{"type", "WhitespaceSplit"}}, spec["decoder"]})}};
        for (auto id = 10; id < kVocabulary; ++id)
            spec["added_tokens"].push_back({{"id", id},
                                            {"content", "<fixture_" + std::to_string(id) + ">"},
                                            {"special", true}});
        const Tokenizer tokenizer(spec.dump());
        require(tokenizer.encode("ab") == std::vector<std::int32_t>{7, 8},
                "Unigram accumulation must preserve the better near-tie path");
        const auto tokens = encode_document(tokenizer, "Q　é", R"([["DATE:",[8,27,51,65]]])");
        require(tokens.size() == 5 && tokens[0].id == 4 && tokens[1].id == 6 && tokens[2].id == 1 &&
                    tokens[3].id == 5 && tokens[4].id == 1,
                "prompt, separators and OCR word tokens must preserve order");
        require(tokens[0].box == Box{} && tokens[3].box == Box{8, 27, 51, 65},
                "the OCR box belongs to the word, not the question");
        require(tokenizer.decode({4, 6, 1}) == "Q é", "Metaspace decode mismatch");
        invalid_box(tokenizer, R"([["DATE:",[2.0,4,8,9]]])");
        invalid_box(tokenizer, R"([["DATE:",[2,4,1001,9]]])");
        invalid_box(tokenizer, R"([["DATE:",[20,4,8,9]]])");
        spec["decoder"]["prepend_scheme"] = "never";
        invalid_tokenizer(spec, "pipeline");
        spec["decoder"]["prepend_scheme"] = "always";
        spec["added_tokens"].back()["special"] = false;
        invalid_tokenizer(spec, "nonspecial");
        spec["added_tokens"].erase(spec["added_tokens"].size() - 1);
        invalid_tokenizer(spec, "cover the decoder vocabulary");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
