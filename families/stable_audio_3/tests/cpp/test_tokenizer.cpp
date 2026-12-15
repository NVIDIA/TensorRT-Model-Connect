/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/stable_audio_3/runtime/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {

auto load(const std::string& data) {
    return trtmc::stable_audio_3::CreateBpeTokenizer(data.data(), data.size());
}

bool rejects(const nlohmann::json& data, const char* expected) {
    try {
        load(data.dump());
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected) != std::string::npos)
            return true;
    }
    std::fprintf(stderr, "Expected rejection of %s\n", expected);
    return false;
}

} // namespace

int main(int argc, char** argv) {
    const auto supported = nlohmann::json::parse(R"({
        "model":{"type":"BPE","vocab":{"a":0,"▁":1},"merges":[]},
        "normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
        "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false}
    })");
    const auto tokenizer = load(supported.dump());
    if (tokenizer->encode("\xc2"
                          "a") != std::vector<std::int32_t>{0}) {
        std::fprintf(stderr, "Malformed UTF-8 swallowed a following token\n");
        return 1;
    }
    if (argc == 2) {
        std::ifstream checkpoint(argv[1]);
        if (!checkpoint)
            return 1;
        load(std::string(std::istreambuf_iterator<char>(checkpoint),
                         std::istreambuf_iterator<char>()));
    }

    auto unknown_split = supported;
    unknown_split["pre_tokenizer"] = nlohmann::json::parse(R"({
        "type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"[ab]+"},"behavior":"Isolated","invert":false}
        ]
    })");
    auto unknown_normalizer = supported;
    unknown_normalizer["normalizer"] = {{"type", "NFKC"}};
    auto invalid_vocab = supported;
    invalid_vocab["model"]["vocab"]["▁"] = 0;
    auto invalid_added_token = supported;
    invalid_added_token["added_tokens"] = {{{"content", "extra"}, {"id", 3}}};
    auto invalid_merge = supported;
    invalid_merge["model"]["merges"] = {{"a", "▁"}};
    const bool split_rejected = rejects(unknown_split, "Split");
    const bool normalizer_rejected = rejects(unknown_normalizer, "normalizer");
    return split_rejected && normalizer_rejected && rejects(invalid_vocab, "vocab") &&
                   rejects(invalid_added_token, "added token") && rejects(invalid_merge, "merge")
               ? 0
               : 1;
}
