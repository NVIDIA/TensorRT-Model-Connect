/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/tokenizer.h"

#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
    try {
        if (argc != 3)
            return 1;
        std::ifstream f(argv[1]), input(argv[2]);
        trtmc::colqwen2::Tokenizer t(nlohmann::json::parse(f));
        const auto inputs = nlohmann::json::parse(input);
        nlohmann::json out = {{"queries", nlohmann::json::array()},
                              {"document", t.encode_document()}};
        for (const auto& q : inputs.at("queries"))
            out["queries"].push_back(t.encode_query(q));
        std::cout << out.dump() << '\n';
        return 0;
    } catch (...) {
        return 1;
    }
}
