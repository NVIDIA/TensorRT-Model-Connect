/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus/runtime/tokenizer.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    const std::string data = R"({
      "model": {"unk_id": 2, "vocab": [["<pad>",0],["</s>",0],["<unk>",-10],
        ["▁hello",-1],["▁world",-1],["!",-1]]},
      "pre_tokenizer": {"type":"Metaspace", "add_prefix_space":true},
      "added_tokens": [{"id":0,"content":"<pad>","special":true},
        {"id":1,"content":"</s>","special":true},
        {"id":6,"content":"<mask_1>","special":true},
        {"id":7,"content":"extra","special":false}]
    })";
    auto tokenizer = trtmc::pegasus::CreateUnigramTokenizer(data.data(), data.size(), 8, false);
    const std::vector<std::int32_t> expected{3, 4, 5};
    if (tokenizer->encode("hello world!") != expected ||
        tokenizer->decode(expected) != "hello world!" || tokenizer->encode("").size() != 0 ||
        tokenizer->id_for_token("</s>") != 1)
        throw std::runtime_error("Pegasus Unigram token IDs or framing changed");
    if (tokenizer->encode("hello😀😀!😀😀") != std::vector<std::int32_t>{3, 2, 5, 2} ||
        tokenizer->encode("hello\xE2") != std::vector<std::int32_t>{3, 2} ||
        tokenizer->decode({3, 6, 7}) != "helloextra")
        throw std::runtime_error("Pegasus Unigram unknown spans or added tokens changed");

    const auto reject = [](const nlohmann::json& fixture) {
        const auto text = fixture.dump();
        try {
            trtmc::pegasus::CreateUnigramTokenizer(text.data(), text.size(), 8, false);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("Invalid Pegasus tokenizer was accepted");
    };
    auto invalid = nlohmann::json::parse(data);
    invalid["model"]["vocab"][0] = {"<pad>"};
    reject(invalid);
    invalid = nlohmann::json::parse(data);
    invalid["added_tokens"][0]["id"] = 4294967296ULL;
    reject(invalid);
    invalid = nlohmann::json::parse(data);
    invalid["pre_tokenizer"]["prepend_scheme"] = "never";
    reject(invalid);
    auto sparse = nlohmann::json::parse(data);
    sparse["added_tokens"][3]["id"] = 2147483646;
    const auto text = sparse.dump();
    auto sparse_tokenizer =
        trtmc::pegasus::CreateUnigramTokenizer(text.data(), text.size(), 2147483647, false);
    if (sparse_tokenizer->token_for_id(2147483646) != "extra")
        throw std::runtime_error("Pegasus sparse added token was lost");
    return 0;
}
