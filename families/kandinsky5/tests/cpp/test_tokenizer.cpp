/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kandinsky5/runtime/tokenizer.h"

#include <string>
#include <vector>
int main() {
    const std::string json =
        R"json({"model": {"type": "BPE", "vocab": {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "r": 3, "e": 4, "d</w>": 5, "re": 6, "red</w>": 7, ".</w>": 8, "Ġ": 9}, "merges": ["r e", "re d</w>"], "end_of_word_suffix": "</w>"}, "normalizer": {"type": "Sequence", "normalizers": [{"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}, {"type": "Lowercase"}]}, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"}, "behavior": "Removed", "invert": true}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}]}, "post_processor": {"type": "RobertaProcessing", "cls": ["<|startoftext|>", 0], "sep": ["<|endoftext|>", 1]}, "added_tokens": [{"id": 0, "content": "<|startoftext|>", "special": true}, {"id": 1, "content": "<|endoftext|>", "special": true}]})json";
    auto tokenizer = trtmc::kandinsky5::CreateBpeTokenizer(json.data(), json.size(), true);
    if (tokenizer->encode("A \tRED.") != std::vector<int32_t>{0, 2, 7, 8, 1})
        return 1;
    if (tokenizer->encode("") != std::vector<int32_t>{0, 1})
        return 1;
    if (tokenizer->encode(" \t\n") != std::vector<int32_t>{0, 1})
        return 1;
    return 0;
}
