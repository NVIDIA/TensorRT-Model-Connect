/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pixtral_mlx/runtime/tokenizer.h"

#include <string>

int main() {
    const std::string fixture = R"json({
      "model":{"type":"BPE","vocab":{"C":0,"A":1,"T":2,"CA":3,"CAT":4,"<s>":5,"[IMG]":6,"[INST]":7,"[/INST]":8},"merges":[["C","A"],["CA","T"]]},
      "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
      "post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true},
      "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
      "added_tokens":[{"id":5,"content":"<s>","special":true},{"id":6,"content":"[IMG]","special":true},{"id":7,"content":"[INST]","special":true},{"id":8,"content":"[/INST]","special":true}]
    })json";
    auto tokenizer = trtmc::pixtral_mlx::CreateBpeTokenizer(fixture.data(), fixture.size(), false);
    if (tokenizer->encode("<s>[INST][IMG]CAT[/INST]") != std::vector<int32_t>{5, 7, 6, 4, 8})
        return 1;
    if (!tokenizer->encode("").empty() || tokenizer->decode({4}) != "CAT")
        return 1;
    return 0;
}
