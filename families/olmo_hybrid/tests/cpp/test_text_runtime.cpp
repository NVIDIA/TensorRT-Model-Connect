/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo_hybrid/runtime/sampler.h"
#include "families/olmo_hybrid/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {

void require(bool expected, const char* message) {
    if (!expected)
        throw std::runtime_error(message);
}

void test_sampling() {
    using namespace trtmc::olmo_hybrid;
    const float largest = std::numeric_limits<float>::max();
    const float opposite[] = {largest, -largest};
    SamplingParams params;
    params.temperature = largest;
    params.seed = 5;
    params.top_k = 0;
    params.eos_token_ids = {1};
    const auto draw = create_sampler(params)->sample(opposite, 2, params);
    require(draw.token_id == 1 && draw.is_eos, "logit subtraction must not truncate the tail");

    const float tiny = std::numeric_limits<float>::min();
    const float close[] = {0.0F, -tiny};
    params.temperature = tiny;
    require(create_sampler(params)->sample(close, 2, params).token_id == 1,
            "positive temperature must retain its distribution");
    const float tied[] = {0.0F, 0.0F};
    params.temperature = std::numeric_limits<double>::min();
    require(create_sampler(params)->sample(tied, 2, params).token_id == 1,
            "the F64 temperature must survive conversion from the Task config");
    params.top_k = 1;
    params.top_p = 0.99F;
    params.temperature = 1.0F;
    const float within_top_p[] = {0.0F, -0.5F};
    require(create_sampler(params)->sample(within_top_p, 2, params).token_id == 1,
            "active top-p must sample the full vocabulary with default top-k");
    params.top_k = 2;
    const float capped_top_p[] = {0.0F, -0.5F, -0.6F};
    require(create_sampler(params)->sample(capped_top_p, 3, params).token_id == 1,
            "active top-p must preserve a top-k cap above one");
    params.top_k = 1;
    params.top_p = 1.0;
    require(create_sampler(params)->sample(within_top_p, 2, params).token_id == 0,
            "default sampling must stay greedy");
}

void tokenize(const char* filename) {
    std::ifstream input(filename, std::ios::binary);
    require(input.good(), "could not open tokenizer file");
    const std::string document{std::istreambuf_iterator<char>(input), {}};
    const auto tokenizer = trtmc::olmo_hybrid::Tokenizer::create(document);
    const auto prompts = nlohmann::json::parse(std::cin);
    nlohmann::json result = nlohmann::json::array();
    for (const auto& row : prompts) {
        const auto text = row.get<std::string>();
        const auto ids = tokenizer->encode(text);
        result.push_back({{"ids", ids}, {"decoded", tokenizer->decode(ids)}});
    }
    std::cout << result.dump() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_sampling();
        if (argc == 2)
            tokenize(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
