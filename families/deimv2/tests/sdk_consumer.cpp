/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/perception.hpp"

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
        auto task = model.task<trtmc::ImageToBoxes>();
        const trtmc::ImageInput image({pixels.data(), pixels.size()},
                                      input.at("height").get<uint32_t>(),
                                      input.at("width").get<uint32_t>());
        auto result = task.run({image}, {{"score_threshold", input.value("threshold", .3)}});
        const auto& view = result.view();
        nlohmann::json boxes = nlohmann::json::array();
        for (uint64_t index = 0; index < view.count; ++index) {
            const auto& b = view.boxes[index];
            boxes.push_back({{"box", {b.box.x_min, b.box.y_min, b.box.x_max, b.box.y_max}},
                             {"score", b.score},
                             {"class_id", b.class_id}});
        }
        std::ofstream(argv[4]) << nlohmann::json{
            {"height", view.image_height},
            {"width", view.image_width},
            {"boxes", boxes}}.dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
