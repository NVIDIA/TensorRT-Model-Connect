/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/text.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        trtmc::ProteinTextToTextRequest request{{input.at("amino_acids").get<std::string>(), {}},
                                                input.at("prompt").get<std::string>()};
        if (input.contains("structure_tokens"))
            request.protein.structure =
                trtmc::ProteinStructureInput{input.at("structure_encoding").get<std::string>(),
                                             input.at("structure_tokens").get<std::string>()};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::ProteinTextToText>().run(
            request, {{"max_new_tokens", input.at("max_new_tokens").get<int64_t>()}});
        auto tokens = result.token_ids();
        std::ofstream(argv[4]) << nlohmann::json{{"text", std::string(result.text())},
                                                 {"token_ids", std::vector<int32_t>(tokens.begin(),
                                                                                    tokens.end())}}
                                      .dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
