/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kandinsky5/runtime/tokenizer.h"

#include <string>
#include <vector>
int main() {
    const std::string json =
        R"json({"model": {"type": "BPE", "vocab": {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "r": 3, "e": 4, "d</w>": 5, "re": 6, "red</w>": 7, ".</w>": 8, "Ġ</w>": 9}, "merges": ["r e", "re d</w>"], "end_of_word_suffix": "</w>"}, "normalizer": {"type": "Sequence", "normalizers": [{"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}, {"type": "Lowercase"}]}, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"}, "behavior": "Removed", "invert": true}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}]}, "post_processor": {"type": "RobertaProcessing", "cls": ["<|startoftext|>", 0], "sep": ["<|endoftext|>", 1]}, "added_tokens": [{"id": 0, "content": "<|startoftext|>", "special": true}, {"id": 1, "content": "<|endoftext|>", "special": true}]})json";
    auto tokenizer = trtmc::kandinsky5::CreateBpeTokenizer(json.data(), json.size(), true);
    if (tokenizer->encode("A \tRED.") != std::vector<int32_t>{0, 2, 7, 8, 1})
        return 1;
    if (tokenizer->encode("") != std::vector<int32_t>{0, 1})
        return 1;
    if (tokenizer->encode(" \t\n") != std::vector<int32_t>{0, 1})
        return 1;
    const auto clean = trtmc::kandinsky5::clean_prompt(" \tA  Red\n");
    if (clean != "A Red")
        return 1;
    const auto entities = trtmc::kandinsky5::clean_prompt(" A&amp;nbsp; &amp;amp; &#x52;ed ");
    if (entities != "A & Red")
        return 1;
    if (trtmc::kandinsky5::clean_prompt("A&emsp;&Tab;&#10;B") != "A B")
        return 1;
    if (trtmc::kandinsky5::clean_prompt("&notit; &#128; &#0; &noentity;") != "¬it; € � &noentity;")
        return 1;
    if (trtmc::kandinsky5::clean_prompt("\x1c"
                                        "A \x1c  B\x1f") != "A \x1c B")
        return 1;
    if (tokenizer->encode(entities) != tokenizer->encode("A & Red"))
        return 1;
    const std::string qwen_json =
        R"json({"model":{"type":"BPE","vocab":{"A":0,"Ġ":1,"R":2,"e":3,"d":4,"Re":5,"Red":6,"ĠRed":7},"merges":["R e","Re d","Ġ Red"]}})json";
    auto qwen = trtmc::kandinsky5::CreateBpeTokenizer(qwen_json.data(), qwen_json.size(), false);
    if (qwen->encode(clean) != std::vector<int32_t>{0, 7})
        return 1;
    return 0;
}
