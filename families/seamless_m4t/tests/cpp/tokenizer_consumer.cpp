/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/seamless_m4t/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: seamless_m4t_tokenizer MODEL DESCRIPTION INPUTS");
        std::ifstream model_file(argv[1], std::ios::binary), description(argv[2]), input(argv[3]);
        const std::string model((std::istreambuf_iterator<char>(model_file)),
                                std::istreambuf_iterator<char>());
        trtmc::seamless_m4t::Tokenizer tokenizer(model, nlohmann::json::parse(description));
        const auto requests = nlohmann::json::parse(input);
        nlohmann::json result = {{"ids", nlohmann::json::array()},
                                 {"decoded", nlohmann::json::array()}};
        for (std::size_t i = 0; i < requests.at("prompts").size(); ++i)
            result["ids"].push_back(tokenizer.encode_prompt(requests.at("prompts").at(i),
                                                            requests.at("source_ids").at(i)));
        for (const auto& ids : requests.at("decode"))
            result["decoded"].push_back(tokenizer.decode(ids.get<std::vector<std::int32_t>>()));
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
