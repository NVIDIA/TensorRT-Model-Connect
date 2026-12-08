/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/speech_to_text/runtime/decoding.h"

#include <array>
#include <cmath>
#include <limits>
#include <vector>

int main() {
    using namespace trtmc::speech_to_text;
    const auto max = std::numeric_limits<float>::max();
    std::array logits{std::vector<float>(kVocabulary, -max), std::vector<float>(kVocabulary, max)};
    logits[0][7] = max;
    const std::array prior{-3.0, 0.0};
    const auto candidates = score_continuations(logits, prior, 5);
    if (candidates.size() != 10 || candidates[0].parent != 0 || candidates[0].token != 7 ||
        candidates[0].score != -3.0 || candidates[1].parent != 1 ||
        std::abs(candidates[1].score + std::log(static_cast<double>(kVocabulary))) > 1e-12)
        return 1;
    const std::vector<std::string> pieces{"<s>",     "<pad>", "</s>", "<unk>",
                                          "▁speech", "less",  "▁day", "▁"};
    const std::array<std::int32_t, 7> ids{2, 4, 5, 3, 6, 7, 2};
    return decode_tokens(ids, pieces) == "speechless day" ? 0 : 2;
}
