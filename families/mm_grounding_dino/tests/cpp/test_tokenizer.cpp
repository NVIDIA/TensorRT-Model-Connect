/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mm_grounding_dino/runtime/tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

int main() {
    const std::string config = R"({
        "decoder": {"type":"WordPiece", "prefix":"##", "cleanup":true},
        "normalizer": {"type":"BertNormalizer", "lowercase":true},
        "model": {"type":"WordPiece", "vocab":{
            "[PAD]":0, "[UNK]":1, "[CLS]":2, "[SEP]":3, "[MASK]":4,
            "cafe":5, "car":6, "—":7, "ς":8, "σ":9, "##ing":10, ",":11
        }}
    })";
    auto tokenizer = trtmc::CreateMMGroundingDinoTokenizer(config.data(), config.size(), true);
    const std::vector<std::int32_t> expected{2, 5, 7, 6, 9, 3};
    if (tokenizer->encode("CAFĒ—c\u200Dar Σ") != expected) {
        std::fputs("WordPiece Unicode normalization differs from BertNormalizer\n", stderr);
        return EXIT_FAILURE;
    }
    if (tokenizer->encode("car\xC3"
                          "—cafe") != std::vector<std::int32_t>{2, 6, 7, 5, 3}) {
        std::fputs("Malformed UTF-8 consumed a valid punctuation token\n", stderr);
        return EXIT_FAILURE;
    }
    if (tokenizer->decode({10}) != "##ing" || tokenizer->decode({6, 10, 11, 5}) != "caring, cafe") {
        std::fputs("WordPiece label decoding differs from the reference\n", stderr);
        return EXIT_FAILURE;
    }
    const auto rejected = [](const std::string& invalid) {
        try {
            trtmc::CreateMMGroundingDinoTokenizer(invalid.data(), invalid.size(), true);
            return false;
        } catch (const std::exception&) {
            return true;
        }
    };
    auto missing_decoder = config;
    const auto decoder_key = missing_decoder.find("\"decoder\"");
    const auto decoder_end = missing_decoder.find('}', decoder_key);
    missing_decoder.erase(decoder_key, decoder_end - decoder_key + 2);
    if (!rejected(missing_decoder)) {
        std::fputs("A missing WordPiece decoder was accepted\n", stderr);
        return EXIT_FAILURE;
    }
    for (const auto& invalid : {std::string{"\"car\":5"}, std::string{"\"car\":6.5"}}) {
        auto changed = config;
        changed.replace(changed.find("\"car\":6"), 7, invalid);
        if (!rejected(changed)) {
            std::fputs("An invalid WordPiece id was accepted\n", stderr);
            return EXIT_FAILURE;
        }
    }
    for (const auto* extra :
         {R"(,"added_tokens":[{"id":6,"content":"cafe","special":true}])",
          R"(,"added_tokens":[{"id":6,"special":true}])",
          R"(,"post_processor":{"type":"BertProcessing","cls":["[CLS]",101.5]})"}) {
        auto changed = config;
        changed.insert(changed.rfind('}'), extra);
        if (!rejected(changed)) {
            std::fputs("An invalid WordPiece special token was accepted\n", stderr);
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
