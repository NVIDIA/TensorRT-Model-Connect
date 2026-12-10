/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vilt/runtime/image_preprocess_seam.h"
#include "families/vilt/runtime/tokenizer.h"

#include <limits>
#include <stdexcept>

int main() {
    const std::string json = R"({"model":{"type":"WordPiece","vocab":{"[UNK]":0,"color":1}},
        "normalizer":{"type":"BertNormalizer","lowercase":true,"strip_accents":true}})";
    const auto tokenizer = trtmc::CreateWordPieceTokenizer(json.data(), json.size(), false);
    for (const auto* text : {"color", "cọlor", "co\u0323lor"})
        if (tokenizer->encode(text) != std::vector<int32_t>{1})
            throw std::runtime_error("ViLT canonical Unicode accent stripping regression");
    trtmc::ViltPreprocessConfig config;
    config.input_image_h = config.input_image_w = 1;
    for (const auto value :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity()}) {
        float pixel[] = {0.5F, value, 0.5F};
        bool rejected = false;
        try {
            trtmc::preprocess_vilt_image(pixel, 1, 1, config);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("ViLT nonfinite RGB input was accepted");
    }
}
