/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/tokenizer.h"

#include <cstdint>
#include <stdexcept>
#include <string>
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
    const auto make_asset = [&asset](int32_t eos_id, int32_t pad_id) {
        std::string serialized = "TRTMCBPE";
        const auto write_u32 = [&serialized](uint32_t value) {
            for (unsigned shift = 0; shift < 32; shift += 8)
                serialized.push_back(static_cast<char>((value >> shift) & 0xff));
        };
        for (int32_t value : {1, 0, 3, 2, eos_id, pad_id, 4, 1})
            write_u32(static_cast<uint32_t>(value));
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& piece = asset.pieces[i];
            const auto type =
                (i == 0 && pad_id < 0) || (i == 1 && eos_id < 0) ? Type::kNormal : piece.type;
            serialized.push_back(static_cast<char>(type));
            write_u32(0);
            write_u32(static_cast<uint32_t>(piece.text.size()));
            serialized += piece.text;
        }
        write_u32(1);
        write_u32(2);
        serialized += "abc";
        return serialized;
    };
    for (bool missing_eos : {true, false}) {
        bool rejected = false;
        try {
            parse_tokenizer_asset(make_asset(missing_eos ? -1 : 1, missing_eos ? 0 : -1));
        } catch (const std::invalid_argument& error) {
            const auto expected = missing_eos ? "missing EOS id" : "missing padding id";
            rejected = std::string_view(error.what()).find(expected) != std::string_view::npos;
        }
        if (!rejected)
            throw std::runtime_error("Tokenizer parser must require EOS and padding IDs");
    }
    const auto parsed = parse_tokenizer_asset(make_asset(1, 0));
    if (parsed.normalization_rules.size() != 1 || parsed.normalization_rules[0].source != "a" ||
        parsed.normalization_rules[0].replacement != "bc")
        throw std::runtime_error("Tokenizer parser must read both normalization lengths first");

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
