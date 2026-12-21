/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            return 1;
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ITextPromptedSegmentation*>(model.get());
        if (!task)
            return 1;
        std::ifstream f(argv[3]);
        const auto requests = nlohmann::json::parse(f);
        auto results = nlohmann::json::array();
        std::vector<float> first;
        trtmc::PromptedSegmentationResult original;
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto& r = requests.at(i);
            std::vector<float> pixels(1008 * 1008 * 3);
            std::ifstream input(r.at("file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!input)
                return 1;
            const auto out = task->segment_prompted_text(pixels.data(), 1008, 1008, r.at("prompt"));
            if (i == 0) {
                first = pixels;
                original = out;
            }
            const auto path =
                std::filesystem::path(argv[4]) / ("mask-" + std::to_string(i) + ".f32");
            std::ofstream masks(path, std::ios::binary);
            masks.write(reinterpret_cast<const char*>(out.masks.data()),
                        out.masks.size() * sizeof(float));
            if (!masks)
                return 1;
            results.push_back({{"mask_file", path.string()},
                               {"iou_scores", out.iou_scores},
                               {"boxes", out.boxes},
                               {"num_masks", out.num_masks},
                               {"height", out.height},
                               {"width", out.width}});
        }
        for (int mode = 0; mode < 9; ++mode) {
            auto pixels = first;
            auto prompt = requests.at(0).at("prompt").get<std::string>();
            if (mode == 2)
                pixels[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                pixels[0] = 1.01F;
            if (mode == 4)
                prompt = "";
            if (mode == 5)
                prompt = std::string(10000, 'a');
            if (mode == 6)
                prompt = "car!";
            if (mode == 7)
                prompt = "猫";
            if (mode == 8)
                pixels[0] = -1.F;
            bool rejected = false;
            try {
                task->segment_prompted_text(mode == 0 ? nullptr : pixels.data(),
                                            mode == 1 ? 1007 : 1008, 1008, prompt);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("sam3_lite_text invalid request accepted");
            const auto recovered =
                task->segment_prompted_text(first.data(), 1008, 1008, requests.at(0).at("prompt"));
            if (recovered.masks != original.masks || recovered.boxes != original.boxes ||
                recovered.iou_scores != original.iou_scores)
                throw std::runtime_error("sam3_lite_text state leaked");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
