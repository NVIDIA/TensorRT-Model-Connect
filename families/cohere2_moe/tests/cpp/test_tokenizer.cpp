/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere2_moe/runtime/tokenizer.h"

#include <nlohmann/json.hpp>

int main() {
    using nlohmann::json;
    json bytes = json::array();
    json decode = json::array();
    for (int byte = 0; byte < 256; ++byte) {
        bytes.push_back(byte);
        decode.push_back({byte});
    }
    const json tables = {
        {"bytes", bytes},
        {"decode", decode},
        {"merge", json::array()},
        {"added",
         {{"<BOS_TOKEN>", 256, true},
          {"ĠĠ", 257, false},
          {"Ġ🙂", 258, false},
          {"<EOS_TOKEN>", 259, true}}},
        {"split", {"[0-9]+", "[a-z]+"}},
    };
    const trtmc::cohere2_moe::Tokenizer tokenizer(tables.dump(), 260, 256);
    const auto ids = tokenizer.encode("ĠĠ", 2);
    if (ids != std::vector<std::int32_t>{256, 257} || tokenizer.decode(ids) != "  " ||
        tokenizer.decode({258, 259}) != "Ġ🙂")
        return 1;
    return 0;
}
