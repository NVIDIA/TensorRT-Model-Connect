/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/chrono_sdnq/runtime/tokenizer.h"

#include <stdexcept>
int main() {
    const std::string data = R"json({
      "model":{"type":"Unigram","unk_id":2,"vocab":[["<pad>",0.0],["</s>",0.0],["<s>",0.0],["▁red",-1.0]]},
      "post_processor":{"type":"TemplateProcessing","single":[
        {"Sequence":{"id":"A","type_id":0}},
        {"SpecialToken":{"id":"</s>","type_id":0}}
      ]}
    })json";
    auto tokenizer = trtmc::chrono_sdnq::CreateUnigramTokenizer(data.data(), data.size(), true);
    if (tokenizer->encode("red") != std::vector<int32_t>{3, 1})
        throw std::runtime_error("an EOS-only template must not infer BOS from the vocabulary");
    if (tokenizer->encode("") != std::vector<int32_t>{1})
        throw std::runtime_error("the empty negative prompt must contain only EOS");
    return 0;
}
