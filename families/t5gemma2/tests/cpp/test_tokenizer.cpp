/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/t5gemma2/runtime/tokenizer.h"

#include <iostream>
#include <nlohmann/json.hpp>

int main() {
    const std::string raw =
        R"json({"model":{"type":"BPE","vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"a":3,"b":4,"ab":5},"merges":[["a","b"]]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}],"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[2],"tokens":["<bos>"]}}}})json";
    try {
        auto tokenizer = trtmc::CreateBpeTokenizer(raw.data(), raw.size(), true);
        if (tokenizer->encode("ab") != std::vector<int32_t>{2, 5})
            throw std::runtime_error("Encoder BOS or ranked BPE merge mismatch");
        if (tokenizer->decode({2, 5, 1}) != "ab")
            throw std::runtime_error("Decoder special tokens were not filtered");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
