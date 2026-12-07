/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/align/runtime/preprocess.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* description) {
    if (!condition)
        throw std::runtime_error(description);
}

} // namespace

int main() {
    using namespace trtmc::align;
    const WordPiece tokenizer("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncafe\ncar\n##s\n!\n车\n");
    const auto text = tokenizer.encode("CAFÉ cars!车 [MASK]");
    constexpr std::array<int, 9> expected{2, 5, 6, 7, 8, 9, 4, 3, 0};
    for (std::size_t i = 0; i < expected.size(); ++i)
        check(text.ids[i] == expected[i], "Unexpected WordPiece token");
    check(text.attention_bias[7] == 0 && text.attention_bias[8] < -10000,
          "Padding tokens must be excluded from attention");

    std::string long_prompt;
    for (std::size_t i = 0; i < kTextLength; ++i)
        long_prompt += "car ";
    const auto truncated = tokenizer.encode(long_prompt);
    check(truncated.ids.back() == 3 && truncated.attention_bias.back() == 0,
          "Truncation must preserve the final SEP token");

    const auto image = prepare_pixels(std::array<float, 3>{1.0F, 0.0F, 1.0F}, 1, 1);
    constexpr auto plane = kImageSize * kImageSize;
    check(image.size() == 3 * plane && image[0] == 1 && image[plane] == -1 && image[2 * plane] == 1,
          "Expected rescaled pixels in planar RGB order");

    // A float product overflows for these valid finite features, even though
    // the temperature-scaled cosine fits in a float.
    constexpr float large = std::numeric_limits<float>::max();
    constexpr std::array<float, 2> first{large, large};
    constexpr std::array<float, 2> second{large, 0.0F};
    const float score = relevance(first, second, 0.5F);
    check(std::abs(score - std::sqrt(2.0F)) < 1e-6F,
          "Relevance reduction overflowed or lost the checkpoint temperature");

    constexpr float small = std::numeric_limits<float>::min();
    constexpr std::array<float, 2> tiny{small, -small};
    check(std::abs(relevance(tiny, tiny, 1.0F) - 1) < 1e-6F,
          "Relevance norm underflowed on small finite features");
}
