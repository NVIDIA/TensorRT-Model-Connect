/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace {
nlohmann::json encode(const trtmc::ObjectDetectionResult& value) {
    auto boxes = nlohmann::json::array();
    for (const auto& box : value.boxes)
        boxes.push_back({{"class_id", box.class_id},
                         {"score", box.score},
                         {"box", {box.x_min, box.y_min, box.x_max, box.y_max}}});
    return {{"boxes", boxes}, {"height", value.image_height}, {"width", value.image_width}};
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: dfine_e2e BUNDLE RUNTIME_ROOT INPUTS_JSON");
        std::ifstream file(argv[3]);
        const auto inputs = nlohmann::json::parse(file);
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IObjectDetection*>(model.get());
        if (!task)
            throw std::runtime_error("dfine missing object-detection Task");
        auto outputs = nlohmann::json::array();
        std::vector<float> first;
        int first_h = 0, first_w = 0;
        for (const auto& item : inputs) {
            const int h = item.at("height"), w = item.at("width");
            if (h <= 0 || w <= 0 || h > 8192 || w > 8192)
                throw std::invalid_argument("invalid fixture geometry");
            std::vector<float> pixels(static_cast<std::size_t>(h) * w * 3);
            std::ifstream input(item.at("file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!input)
                throw std::runtime_error("cannot read RGB fixture");
            if (outputs.empty()) {
                first = pixels;
                first_h = h;
                first_w = w;
            }
            outputs.push_back(encode(task->detect(pixels.data(), h, w)));
        }
        for (int mode = 0; mode < 4; ++mode) {
            auto pixels = first;
            if (mode == 2)
                pixels[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                pixels[0] = 1.1F;
            bool rejected = false;
            try {
                task->detect(mode == 0 ? nullptr : pixels.data(), mode == 1 ? 0 : first_h, first_w);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("dfine accepted an invalid RGB request");
        }
        if (encode(task->detect(first.data(), first_h, first_w)) != outputs.at(0))
            throw std::runtime_error("dfine state leaked after rejected input");
        std::cout << outputs.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
