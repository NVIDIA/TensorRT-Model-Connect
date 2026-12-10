/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <trtmc/features.hpp>

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        std::ifstream stream(argv[3], std::ios::binary);
        if (!stream)
            throw std::runtime_error("could not open the prompt file");
        std::string text{std::istreambuf_iterator<char>(stream), {}};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::MaskedTextToTokenScores>().run({std::move(text)});
        if (result.vocabulary_id() != "nystromformer")
            throw std::runtime_error("unexpected vocabulary");
        const auto ranked = trtmc::rank_masked_tokens(result, 1);
        std::cout << "{\"best_ids\":[";
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            if (i != 0)
                std::cout << ',';
            std::cout << ranked[i].candidates.at(0).token_id;
        }
        std::cout << "]}\n";
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
