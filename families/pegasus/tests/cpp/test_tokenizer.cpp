/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus/runtime/tokenizer.h"

#include <stdexcept>
#include <string>
#include <vector>

int main() {
    const std::string data = R"({
      "model": {"unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",-10],
        ["▁hello",-1],["▁world",-1],["!",-1]]},
      "pre_tokenizer": {"type":"Metaspace", "add_prefix_space":true},
      "added_tokens": [{"id":0,"content":"<pad>","special":true},
        {"id":1,"content":"</s>","special":true}]
    })";
    auto tokenizer = trtmc::pegasus::CreateUnigramTokenizer(data.data(), data.size(), false);
    const std::vector<std::int32_t> expected{3, 4, 5};
    if (tokenizer->encode("hello world!") != expected ||
        tokenizer->decode(expected) != "hello world!" ||
        tokenizer->encode("").size() != 0 || tokenizer->id_for_token("</s>") != 1)
        throw std::runtime_error("Pegasus Unigram token IDs or framing changed");
    return 0;
}
