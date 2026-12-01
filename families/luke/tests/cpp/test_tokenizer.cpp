/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/luke/runtime/relation_input.h"

#include <fstream>
#include <iostream>
int main() try {
    nlohmann::json request;
    std::cin >> request;
    std::ifstream file(request.at("tokenizer_path").get<std::string>(), std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(file)), {});
    auto tokenizer = trtmc::CreateBpeTokenizer(data.data(), data.size(), false);
    const std::string text = request.at("text");
    const trtmc::internal::TextEntityPairToRelationScoresRequest input{
        text,
        {request.at("subject")[0], request.at("subject")[1]},
        {request.at("object")[0], request.at("object")[1]}};
    const auto result = trtmc::luke::encode_relation(*tokenizer, input, request.at("config"));
    std::cout << nlohmann::json{{"input_ids", result.ids},
                                {"attention_mask", result.valid},
                                {"position_ids", result.positions},
                                {"entity_position_ids", result.entity_positions}}
                     .dump()
              << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
