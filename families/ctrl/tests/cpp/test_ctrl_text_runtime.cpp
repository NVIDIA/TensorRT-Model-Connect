/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ctrl/runtime/runtime_config.h"
#include "families/ctrl/runtime/sampler.h"
#include "families/ctrl/runtime/tokenizer.h"

#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using trtmc::ctrl::Tokenizer;

namespace {

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check_fixtures() {
    auto runtime = nlohmann::json::parse(R"({
        "vocab_size": 5, "num_hidden_layers": 1, "num_attention_heads": 2,
        "head_dim": 4, "max_cache_length": 8, "precision": "fp32",
        "eos_token_ids": [0, 1]
    })");
    const auto valid_config = trtmc::ctrl::parse_runtime_config(runtime.dump());
    check(valid_config.eos_token_ids == std::vector<std::int32_t>{0, 1},
          "distinct EOS IDs including zero are valid");
    runtime["eos_token_ids"].push_back(0);
    bool refused_duplicate_eos = false;
    try {
        (void)trtmc::ctrl::parse_runtime_config(runtime.dump());
    } catch (const std::runtime_error& error) {
        refused_duplicate_eos =
            std::string_view(error.what()) == "CTRL runtime.json repeats an EOS id";
    }
    check(refused_duplicate_eos, "repeated EOS IDs must be rejected");
    runtime["eos_token_ids"] = {0, 1};
    for (const char* precision : {"fp16", "bf16"}) {
        runtime["precision"] = precision;
        (void)trtmc::ctrl::parse_runtime_config(runtime.dump());
    }
    runtime["precision"] = "int8";
    bool refused_precision = false;
    try {
        (void)trtmc::ctrl::parse_runtime_config(runtime.dump());
    } catch (const std::runtime_error&) {
        refused_precision = true;
    }
    check(refused_precision, "an unknown precision must be rejected");

    for (int seed = 0; seed < 32; ++seed) {
        trtmc::ctrl::SamplingParams params;
        params.temperature = 1;
        params.top_k = 0;
        params.min_p = 0.5;
        params.top_p = 0.6;
        params.seed = seed;
        trtmc::ctrl::Sampler sampler(params);
        // Weights are 1.0, 0.6 and 0.4. After min-p, the top token
        // alone covers over 60% of the remaining mass.
        check(sampler.sample({0.0F, -0.5108256F, -0.9162907F}) == 0,
              "top-p mass must be computed after min-p truncation");
    }

    Tokenizer tokenizer(R"({
        "format":"ctrl-bpe-v1",
        "vocab":{"<unk>":0,"a":1,"b":2,"ab":3,"a@@":4,"\n":5,"b@@":6,"":7},
        "merges":[["a","b</w>"]]
    })");
    check(tokenizer.encode("ab\u00a0a", 2) == std::vector<std::int32_t>{3, 1},
          "BPE or Unicode whitespace differs");
    check(tokenizer.encode("a\nb", 3) == std::vector<std::int32_t>{4, 5, 2},
          "attached line feed must participate in BPE");
    check(tokenizer.encode("a<unk>b", 3) == std::vector<std::int32_t>{1, 0, 2},
          "the literal unknown token must split the source");
    check(tokenizer.encode("🦙", 1) == std::vector<std::int32_t>{0},
          "unknown Unicode character must produce one token");
    check(tokenizer.decode({4, 5, 2}) == "a\n b", "newline decode differs");
    check(tokenizer.decode({4, 0, 2}) == "ab", "unknown token must be omitted from decoding");
    check(tokenizer.decode({4, 6}) == "ab@@", "a trailing continuation marker must be preserved");
    check(tokenizer.decode({1, 7, 2}) == "a  b",
          "the empty vocabulary token must remain decodable");
    Tokenizer reordered(R"({
        "format":"ctrl-bpe-v1",
        "vocab":{"<unk>":0,"ab@@":1,"aba@@":2,"b@@":3,"x":4},
        "merges":[["ab","a"],["a","b"]]
    })");
    check(reordered.encode("ababx", 4) == std::vector<std::int32_t>{1, 1, 4},
          "all occurrences of a chosen merge must run before another rank is chosen");
    check(tokenizer.encode("ab a", 2) == std::vector<std::int32_t>{3, 1},
          "valid text is accepted when its tokens fit the budget");
    try {
        tokenizer.encode("ab a", 1);
        throw std::runtime_error("accepted an over-budget prompt");
    } catch (const std::invalid_argument&) {
    }
    try {
        tokenizer.encode("\xC0\x80", 2);
        throw std::runtime_error("accepted invalid UTF-8");
    } catch (const std::invalid_argument&) {
    }
}

} // namespace

int main(int argc, char**) {
    if (argc == 1) {
        check_fixtures();
        return 0;
    }
    const auto request = nlohmann::json::parse(std::cin);
    Tokenizer tokenizer(request.at("tokenizer").dump());
    nlohmann::json result;
    result["encoded"] = nlohmann::json::array();
    result["decoded"] = nlohmann::json::array();
    for (const auto& text : request.at("prompts"))
        result["encoded"].push_back(tokenizer.encode(text.get<std::string>(), 4096));
    for (const auto& ids : request.at("ids"))
        result["decoded"].push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
    std::cout << result.dump() << '\n';
}
