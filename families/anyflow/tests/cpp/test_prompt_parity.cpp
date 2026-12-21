/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/anyflow/runtime/prompt_cleaner.h"
#include "families/anyflow/runtime/prompt_ids.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <sentencepiece_processor.h>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: anyflow_prompt TOKENIZER TABLES\n";
        return 2;
    }
    try {
        std::ifstream file(argv[2]);
        if (!file)
            throw std::runtime_error("Cannot read prompt character tables");
        const std::string tables((std::istreambuf_iterator<char>(file)), {});
        trtmc::anyflow::PromptCleaner cleaner(tables);
        sentencepiece::SentencePieceProcessor tokenizer;
        if (!tokenizer.Load(argv[1]).ok())
            throw std::runtime_error("Cannot read tokenizer");

        std::string record;
        while (std::getline(std::cin, record)) {
            auto prompt = nlohmann::json::parse(record).get<std::string>();
            auto clean = cleaner.clean(prompt);
            const auto ids = trtmc::anyflow::prompt_ids(clean, [&](std::string_view segment) {
                std::vector<int32_t> pieces;
                if (!tokenizer.Encode(segment, &pieces).ok())
                    throw std::runtime_error("Cannot encode prompt");
                return pieces;
            });
            std::cout << nlohmann::json({{"clean", clean}, {"ids", ids}}).dump() << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
