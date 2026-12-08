/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lilt/runtime/document.h"

#include <cmath>
#include <stdexcept>

namespace trtmc::lilt {

Document encode_document(const Tokenizer& tokenizer,
                         const internal::DocumentWordsToTokenFeaturesRequest& input,
                         size_t length) {
    if (length < 4 || length > 512 || input.words.empty() || input.words.size() > length - 2 ||
        input.image.width == 0 || input.image.height == 0)
        throw std::invalid_argument("Invalid LiLT document or sequence length");

    Document result;
    result.ids.reserve(length);
    result.mask.reserve(length);
    result.positions.reserve(length);
    result.layout.reserve(length * 6);
    result.tokens.reserve(length);
    int32_t position = 1;
    const auto append = [&](int32_t id, int64_t word, const std::array<int32_t, 4>& box) {
        result.tokens.push_back({id, word, result.ids.size()});
        result.ids.push_back(id);
        result.mask.push_back(word != -2);
        result.positions.push_back(id == 1 ? 1 : ++position);
        result.layout.insert(result.layout.end(),
                             {box[0], box[1], box[2], box[3], box[3] - box[1], box[2] - box[0]});
    };
    append(0, -1, {});
    for (size_t i = 0; i < input.words.size(); ++i) {
        const auto& word = input.words[i];
        const auto& box = word.box;
        if (!std::isfinite(box.x_min) || !std::isfinite(box.x_max) || !std::isfinite(box.y_min) ||
            !std::isfinite(box.y_max) || box.x_min < 0 || box.y_min < 0 || box.x_max < box.x_min ||
            box.y_max < box.y_min || static_cast<double>(box.x_max) > input.image.width ||
            static_cast<double>(box.y_max) > input.image.height)
            throw std::invalid_argument("LiLT word box must be inside the original image");
        const auto x = [&](float pixel) {
            return static_cast<int32_t>(1000.0 * pixel / input.image.width);
        };
        const auto y = [&](float pixel) {
            return static_cast<int32_t>(1000.0 * pixel / input.image.height);
        };
        const std::array<int32_t, 4> normalized{x(box.x_min), y(box.y_min), x(box.x_max),
                                                y(box.y_max)};
        const auto ids = tokenizer.encode_word(word.text, length - result.ids.size() - 1);
        for (const auto id : ids)
            append(id, static_cast<int64_t>(i), normalized);
    }
    append(2, -1, {});
    while (result.ids.size() < length)
        append(1, -2, {});
    return result;
}

} // namespace trtmc::lilt
