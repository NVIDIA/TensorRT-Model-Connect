/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flaubert/runtime/config.h"

#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
    using trtmc::flaubert::parse_runtime_config;
    const auto config = parse_runtime_config(
        R"({"sequence_length":512,"vocab_size":67542,"pad_token_id":2,"mask_token_id":5})");
    if (config.length != 512 || config.vocabulary != 67542 || config.pad != 2 || config.mask != 5) {
        std::cerr << "Valid FlauBERT runtime configuration did not round trip\n";
        return 1;
    }

    for (
        const std::string_view input : {
            R"({"sequence_length":512,"vocab_size":67542,"pad_token_id":2,"mask_token_id":5,"mask_token_id":6})",
            R"({"sequence_length":512,"vocab_size":67542,"pad_token_id":2,"pad_token_id":2,"mask_token_id":5})",
        }) {
        try {
            (void)parse_runtime_config(input);
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find("Duplicate FlauBERT runtime field") == 0)
                continue;
            std::cerr << error.what() << '\n';
            return 1;
        }
        std::cerr << "Duplicate key accepted: " << input << '\n';
        return 1;
    }
}
