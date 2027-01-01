/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/weights.h"

#include <iostream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 4 && !(argc == 5 && std::string(argv[4]) == "packed"))
        return 2;
    try {
        trtmc::minimax_m2::Weights weights{trtmc::BundleReader(argv[1])};
        const int n = std::stoi(argv[2]), k = std::stoi(argv[3]);
        if (argc == 4) {
            std::cout << nlohmann::json(weights.projection("projection", n, k)) << '\n';
            return 0;
        }
        const auto [weight, scale] = weights.packed_projection("projection", n, k);
        const auto* bytes = static_cast<const unsigned char*>(weight.tensor.data);
        const auto* scales = static_cast<const float*>(scale.tensor.data);
        std::cout
            << nlohmann::json{{"weight", std::vector<int>(bytes, bytes + weight.tensor.nbytes())},
                              {"scale", std::vector<float>(scales, scales + scale.tensor.numel())},
                              {"scale_shape", scale.tensor.shape}}
            << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
