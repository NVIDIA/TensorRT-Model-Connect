/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/image.hpp"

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
        std::ifstream file(input.at("pixels_file").get<std::string>(), std::ios::binary);
        std::vector<uint8_t> pixels((std::istreambuf_iterator<char>(file)),
                                    std::istreambuf_iterator<char>());
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::ImagesTextToImageEdit>();
        trtmc::ImagesTextToImageEditRequest request{
            {trtmc::ImageInput({pixels.data(), pixels.size()}, input.at("height").get<uint32_t>(),
                               input.at("width").get<uint32_t>())},
            input.value("prompt", std::string{})};
        auto result = task.run(request);
        auto values = result.pixels();
        std::ofstream raw(std::string(argv[4]) + ".f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        std::ofstream(argv[4]) << nlohmann::json{
            {"height", result.height()},
            {"width", result.width()},
            {"channels",
             result.channels()}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
