/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt/runtime/image_preprocess.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: pvt_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_DIRECTORY");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("runtime.json");
        const auto json = nlohmann::json::parse(data.begin(), data.end());
        trtmc::PvtPreprocessConfig preprocess;
        preprocess.input_image_h = preprocess.input_image_w = json.at("image_size");
        preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
        preprocess.image_std = json.at("image_std").get<std::vector<float>>();
        preprocess.resample =
            static_cast<trtmc::PvtResample>(json.at("resample").get<std::int32_t>());
        auto model = trtmc::load_task(bundle, argv[2]);
        auto* task = dynamic_cast<trtmc::IImageClassification*>(model.get());
        if (!task || std::string(task->task()) != "classification")
            throw std::runtime_error("PVT does not expose the abstract image classification Task");
        nlohmann::json results = nlohmann::json::array();
        std::size_t index = 0;
        for (const auto& request : requests) {
            auto pixels = request.at("pixels").get<std::vector<float>>();
            const auto height = request.at("height").get<std::int32_t>();
            const auto width = request.at("width").get<std::int32_t>();
            if (height <= 0 || width <= 0 ||
                pixels.size() != static_cast<std::size_t>(height) * width * 3)
                throw std::invalid_argument("PVT test request has invalid image storage");
            const auto normalized =
                trtmc::preprocess_pvt_image(pixels.data(), height, width, preprocess);
            std::ofstream output(std::string(argv[4]) + "/preprocess-" + std::to_string(index++) +
                                     ".bin",
                                 std::ios::binary);
            output.write(reinterpret_cast<const char*>(normalized.data()),
                         normalized.size() * sizeof(float));
            if (!output)
                throw std::runtime_error("PVT could not save preprocessing boundary");
            const auto result = task->classify(pixels.data(), height, width);
            results.push_back({{"logits", result.logits},
                               {"top_class", result.top_class},
                               {"top_score", result.top_score}});
        }
        bool rejected = false;
        try {
            task->classify(nullptr, 0, 0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("PVT accepted an empty image");
        const auto& first = requests.at(0);
        const auto pixels = first.at("pixels").get<std::vector<float>>();
        const auto retry = task->classify(pixels.data(), first.at("height"), first.at("width"));
        if (retry.logits != results.at(0).at("logits").get<std::vector<float>>())
            throw std::runtime_error("PVT state leaked after a rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
