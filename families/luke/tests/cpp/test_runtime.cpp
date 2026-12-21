/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/features.hpp"

#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    trtmc::LoadOptions options;
    options.runtime_root = argv[2];
    nlohmann::json request;
    std::cin >> request;
    const auto result = trtmc::Model::load(argv[1], options)
                            .task<trtmc::TextEntityPairToRelationScores>()
                            .run({request.at("text"),
                                  {request.at("subject")[0], request.at("subject")[1]},
                                  {request.at("object")[0], request.at("object")[1]}});
    std::vector<std::string> labels;
    for (auto label : result.labels())
        labels.emplace_back(label);
    std::cout << nlohmann::json{{"labels", labels},
                                {"scores", std::vector<float>(result.scores().begin(),
                                                              result.scores().end())},
                                {"kind", result.kind()}}
                     .dump()
              << '\n';
}
