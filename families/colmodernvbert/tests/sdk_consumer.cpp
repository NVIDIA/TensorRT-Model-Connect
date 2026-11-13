/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colmodernvbert/runtime/image_preprocess.h"
#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        std::ifstream f(input.at("pixels_file").get<std::string>(), std::ios::binary);
        std::vector<uint8_t> pixels((std::istreambuf_iterator<char>(f)), {});
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::TextImageToRelevance>();
        trtmc::ImageInput image({pixels.data(), pixels.size()}, input.at("height").get<uint32_t>(),
                                input.at("width").get<uint32_t>());
        auto result = task.run({input.at("query").get<std::string>(), image});
        auto prepared = trtmc::colmodernvbert::prepare_document(
            {pixels.data(), pixels.size(), input.at("height").get<uint32_t>(),
             input.at("width").get<uint32_t>(), 3, trtmc::internal::ImageFormat::UInt8});
        std::ofstream raw(std::string(argv[4]) + ".pixels.f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(prepared.data()), prepared.size() * sizeof(float));
        std::ofstream(argv[4]) << nlohmann::json{
            {"score", result.score()},
            {"kind", result.kind()}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
