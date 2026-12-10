/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: test_big_bird_runtime BUNDLE RUNTIME_ROOT INPUT_JSON LOGITS_FILE\n";
        return 2;
    }
    try {
        std::ifstream file(argv[3]);
        const auto input = nlohmann::json::parse(file);
        auto ids = input.at("token_ids").get<std::vector<std::int64_t>>();
        if (ids.empty() || ids.size() > 4096 || input.at("blocked_attention") != "none")
            throw std::invalid_argument("Invalid BigBird test input sequence or blocked attention");
        const auto length = ids.size();
        const trtmc::TextPredictionPositionsToTokenScoresRequest request{
            std::move(ids),
            input.at("attention_mask").get<std::vector<std::uint8_t>>(),
            input.at("segment_ids").get<std::vector<std::int64_t>>(),
            std::vector<std::uint8_t>(length * length, 0),
            input.at("prediction_positions").get<std::vector<std::uint64_t>>(),
        };
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto scores = model.task<trtmc::TextPredictionPositionsToTokenScores>().run(request);
        const auto logits = scores.logits();
        std::ofstream output(argv[4], std::ios::binary);
        output.write(reinterpret_cast<const char*>(logits.values.data()),
                     static_cast<std::streamsize>(logits.values.size() * sizeof(float)));
        output.close();
        if (!output)
            throw std::runtime_error("Could not write BigBird logits");
        auto positions = nlohmann::json::array();
        for (const auto& token : scores.positions())
            positions.push_back({token.token_index, token.token_id});
        std::cout << nlohmann::json{{"rows", logits.rows},
                                    {"columns", logits.columns},
                                    {"positions", positions},
                                    {"vocabulary_id", scores.vocabulary_id()}}
                         .dump()
                  << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
