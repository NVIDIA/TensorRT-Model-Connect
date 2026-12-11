/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_rec/runtime/preprocess.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[1]) >> input;
        const auto pixels = input.at("pixels").get<std::vector<uint8_t>>();
        const auto values = trtmc::pp_ocrv5_rec::preprocess(
            {pixels.data(), pixels.size(), input.at("height").get<uint32_t>(),
             input.at("width").get<uint32_t>(), 3, trtmc::internal::ImageFormat::UInt8});
        std::ofstream out(argv[2], std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
