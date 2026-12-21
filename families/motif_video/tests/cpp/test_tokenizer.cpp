/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/motif_video/runtime/tokenizer.h"

#include <string>
#include <vector>
int main() {
    const std::string json =
        R"json({"model": {"type": "BPE", "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "a": 3}, "merges": []}, "normalizer": null, "pre_tokenizer": null, "decoder": null, "added_tokens": [{"id": 2, "content": "<bos>", "special": true}], "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}], "pair": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}}}})json";
    auto tokenizer = trtmc::motif_video::CreateBpeTokenizer(json.data(), json.size(), true);
    if (tokenizer->encode("") != std::vector<int32_t>{2})
        return 1;
    if (tokenizer->encode("a") != std::vector<int32_t>{2, 3})
        return 1;
    return 0;
}
