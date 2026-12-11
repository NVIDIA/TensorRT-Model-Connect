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
        auto task = model.task<trtmc::ImageToSemanticSegmentation>();
        const trtmc::ImageInput image({pixels.data(), pixels.size()},
                                      input.at("height").get<uint32_t>(),
                                      input.at("width").get<uint32_t>());
        auto result = task.run({image}, {{"mask_threshold", input.value("threshold", 0.3)}});
        const auto& view = result.view();
        std::ofstream scores(std::string(argv[4]) + ".f32", std::ios::binary);
        scores.write(reinterpret_cast<const char*>(view.class_scores),
                     view.score_count * sizeof(float));
        std::ofstream labels(std::string(argv[4]) + ".i32", std::ios::binary);
        labels.write(reinterpret_cast<const char*>(view.labels),
                     view.pixel_count * sizeof(int32_t));
        std::ofstream(argv[4]) << nlohmann::json{{"height", view.height},
                                                 {"width", view.width},
                                                 {"score_height", view.score_height},
                                                 {"score_width", view.score_width},
                                                 {"score_kind", view.score_kind},
                                                 {"class_ids",
                                                  std::vector<int32_t>(view.class_ids.data,
                                                                       view.class_ids.data +
                                                                           view.class_ids.size)}}
                                      .dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
