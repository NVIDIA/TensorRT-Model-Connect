/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/layoutlmv2/runtime/image_preprocess.h"
#include "families/layoutlmv2/runtime/tokenizer.h"

#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>

int main() {
    try {
        const nlohmann::json config = {
            {"model",
             {{"type", "WordPiece"},
              {"unk_token", "[UNK]"},
              {"vocab", {{"[UNK]", 0}, {"[CLS]", 1}, {"[SEP]", 2}, {"cafe", 3}, {"ա", 4}}}}},
            {"normalizer", {{"type", "BertNormalizer"}, {"lowercase", true}}},
            {"added_tokens",
             {{{"id", 1}, {"content", "[CLS]"}, {"special", true}},
              {{"id", 2}, {"content", "[SEP]"}, {"special", true}}}}};
        const auto serialized = config.dump();
        const auto tokenizer =
            trtmc::CreateWordPieceTokenizer(serialized.data(), serialized.size(), false);
        for (const auto* text : {"Café", "cafế", "cafe\xcc\x82\xcc\x81"})
            if (tokenizer->encode(text) != std::vector<int32_t>{3})
                throw std::runtime_error(
                    "Canonical accent stripping must cover composed and decomposed text");
        if (tokenizer->encode("Ա") != tokenizer->encode("ա") ||
            tokenizer->encode("Ա") != std::vector<int32_t>{4})
            throw std::runtime_error("Unicode lowercase must cover Armenian text");
        if (tokenizer->encode("cafe𫠠cafe") != std::vector<int32_t>{0} ||
            tokenizer->encode("cafe𫤠cafe") != std::vector<int32_t>{3, 0, 3})
            throw std::runtime_error("CJK boundary must match BertNormalizer");
        std::string repeated;
        for (int i = 0; i < 5000; ++i)
            repeated += "[CLS]";
        if (tokenizer->encode(repeated) != std::vector<int32_t>(5000, 1))
            throw std::runtime_error("Repeated raw markers must retain every token");
        const float pixels[]{0, 0, 0, 1.0F / 255, 1.0F / 255, 1.0F / 255};
        const trtmc::internal::ImageView view{
            pixels, sizeof(pixels), 1, 2, 3, trtmc::internal::ImageFormat::Float32};
        const auto image = trtmc::layoutlmv2::image_pixels(view);
        if (!std::isfinite(image.at(56)) || std::abs(image.at(56) - 0.0044643283F) > 1e-6F)
            throw std::runtime_error(
                "Float resize must retain the pinned Torchvision fractional pixel");
        std::vector<uint8_t> scan(100000 * 32 * 3, 73);
        const trtmc::internal::ImageView tall{
            scan.data(), scan.size(), 100000, 32, 3, trtmc::internal::ImageFormat::UInt8};
        const auto resized = trtmc::layoutlmv2::image_pixels(tall);
        for (const auto pixel : resized)
            if (!std::isfinite(pixel) || std::abs(pixel - 73.0F) > 0.01F)
                throw std::runtime_error("Streaming resize changed tall-scan values");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
