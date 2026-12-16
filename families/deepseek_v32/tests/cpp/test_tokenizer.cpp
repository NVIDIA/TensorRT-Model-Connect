/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v32/runtime/tokenizer.h"

#include <cstdint>
#include <string_view>
#include <vector>

int main() {
    constexpr std::string_view fixture = R"json({
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "Ċ": 2, "ĉ": 3, "ĉb": 4, "!": 5, "!b": 6},
            "merges": [["ĉ", "b"], ["!", "b"]]
        },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"},
                 "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": "[一-龥぀-ゟ゠-ヿ]+"},
                 "behavior": "Isolated", "invert": false},
                {"type": "Split",
                 "pattern": {"Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},
                 "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
            ]
        },
        "decoder": {"type": "ByteLevel"}
    })json";
    auto tokenizer = trtmc::deepseek_v32::CreateBpeTokenizer(fixture.data(), fixture.size(), false);
    const std::vector<std::int32_t> after_newline{0, 2, 4, 5};
    if (tokenizer->encode("a\n\tb!") != after_newline ||
        tokenizer->decode(after_newline) != "a\n\tb!")
        return 1;
    if (tokenizer->encode("!b") != std::vector<std::int32_t>{6})
        return 1;
    return 0;
}
