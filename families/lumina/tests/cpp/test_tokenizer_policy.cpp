/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/tokenizer.h"

#include <stdexcept>
#include <utility>

int main() {
    using namespace trtmc::lumina;
    using Type = SentencePieceType;
    LuminaBpeAsset asset;
    asset.unknown_id = 3;
    asset.bos_id = 2;
    asset.eos_id = 1;
    asset.pad_id = 0;
    asset.add_dummy_prefix = false;
    asset.remove_extra_whitespaces = false;
    asset.byte_fallback = false;
    asset.pieces = {
        {"<pad>", 0, Type::kControl}, {"<eos>", 0, Type::kControl}, {"<bos>", 0, Type::kControl},
        {"<unk>", 0, Type::kUnknown}, {"a", 0, Type::kNormal},      {"b", 0, Type::kNormal},
        {"c", 0, Type::kNormal},      {"bc", -1, Type::kNormal},    {"ab", -1, Type::kNormal},
    };
    LuminaBpeTokenizer tokenizer(std::move(asset));
    if (tokenizer.encode_prompt("abc", 8) != std::vector<int32_t>{2, 4, 7, 1})
        throw std::runtime_error("Gemma merge rank must win before input position");

    const std::string truncated_utf8 = "\xE2\x82";
    for (const bool positive : {false, true}) {
        bool rejected = false;
        try {
            if (positive)
                normalize_caption(truncated_utf8);
            else
                tokenizer.encode_prompt(truncated_utf8, 8);
        } catch (const std::invalid_argument& error) {
            rejected = std::string_view(error.what()).find("valid UTF-8") != std::string_view::npos;
        }
        if (!rejected)
            throw std::runtime_error("Gemma tokenizer did not reject truncated UTF-8");
    }
}
