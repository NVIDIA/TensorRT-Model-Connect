/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/weights.h"

#include <iostream>
int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        trtmc::minimax_m2::Weights weights{trtmc::BundleReader(argv[1])};
        std::cout << nlohmann::json(
                         weights.projection("projection", std::stoi(argv[2]), std::stoi(argv[3])))
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
