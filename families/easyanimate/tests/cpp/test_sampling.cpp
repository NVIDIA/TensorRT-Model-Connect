/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/easyanimate/runtime/sampling.h"
#include "families/easyanimate/runtime/tokenizer.h"

int main() {
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = trtmc::easyanimate::initial_noise(7, 4);
    auto other_seed = trtmc::easyanimate::initial_noise(8, 4);
    if (actual.size() != 4 || other_seed.size() != 4)
        return 1;
    for (size_t i = 0; i < 4; ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-7F) || !std::isfinite(other_seed[i]))
            return 1;
    if (other_seed == actual)
        return 1;
    const std::string tokenizer_json = R"json({
      "model": {"type": "BPE", "vocab": {
        "<unused>": 0, "l": 1, "a": 2, "k": 3, "e": 4,
        "ĉ": 5, "}": 6, "Ċ": 7, "ĉ}": 8, "}Ċ": 9
      }, "merges": [["ĉ", "}"], ["}", "Ċ"]]},
      "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "behavior": "Isolated", "invert": false,
         "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"}},
        {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
      ]},
      "decoder": {"type": "ByteLevel"}
    })json";
    const auto tokenizer = trtmc::easyanimate::CreateBpeTokenizer(
        tokenizer_json.data(), tokenizer_json.size(), false);
    if (tokenizer->encode("lake\t}\n") != std::vector<int32_t>{1, 2, 3, 4, 5, 9})
        return 1;

    trtmc::easyanimate::validate_schedule({{1000.0F, -0.25F}, {750.0F, -0.75F}}, 2);
    try {
        trtmc::easyanimate::validate_schedule({{1000.0F, -0.5F}, {750.0F, -0.75F}}, 2);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 1;
}
