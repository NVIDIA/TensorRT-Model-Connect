/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vivit/runtime/image_preprocess.h"
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: vivit_e2e BUNDLE RUNTIME REQUESTS OUTPUT_DIR");
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IVideoClassification*>(loaded.get());
        if (!task || std::string(task->task()) != "video_classification")
            throw std::runtime_error("ViViT does not expose video classification");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        nlohmann::json results = nlohmann::json::array();
        std::vector<std::vector<float>> first;
        trtmc::VideoClassificationRequest original;
        trtmc::ClassificationResult first_result;
        int index = 0;
        for (const auto& input : requests) {
            std::vector<std::vector<std::uint8_t>> bytes;
            std::vector<std::vector<float>> pixels;
            trtmc::VideoClassificationRequest request;
            bytes.reserve(input.size());
            pixels.reserve(input.size());
            std::ofstream processed(std::string(argv[4]) + "/preprocess-" + std::to_string(index) +
                                        ".bin",
                                    std::ios::binary);
            for (const auto& frame : input) {
                const int h = frame.at("height"), w = frame.at("width");
                if (h < 1 || w < 1 || h > 8192 || w > 8192)
                    throw std::runtime_error("invalid frame fixture");
                bytes.emplace_back(static_cast<std::size_t>(h) * w * 3);
                std::ifstream source(frame.at("file").get<std::string>(), std::ios::binary);
                source.read(reinterpret_cast<char*>(bytes.back().data()), bytes.back().size());
                if (!source)
                    throw std::runtime_error("cannot read frame fixture");
                pixels.emplace_back(bytes.back().size());
                for (std::size_t i = 0; i < pixels.back().size(); ++i)
                    pixels.back()[i] = bytes.back()[i] / 255.F;
                const auto values = trtmc::preprocess_vivit_image(pixels.back().data(), h, w);
                processed.write(reinterpret_cast<const char*>(values.data()),
                                values.size() * sizeof(float));
                // Exercise both supported public frame formats on the same clip.
                const bool use_bytes = request.frames.size() % 2 == 0;
                request.frames.push_back({use_bytes ? static_cast<const void*>(bytes.back().data())
                                                    : pixels.back().data(),
                                          pixels.back().size(), h, w,
                                          use_bytes ? trtmc::VideoFrameFormat::kRgb8
                                                    : trtmc::VideoFrameFormat::kRgbFloat32});
            }
            const auto result = task->classify(request);
            if (index == 0) {
                first = pixels;
                original = request;
                first_result = result;
                for (std::size_t i = 0; i < first.size(); ++i) {
                    original.frames[i].pixels = first[i].data();
                    original.frames[i].format = trtmc::VideoFrameFormat::kRgbFloat32;
                }
            }
            results.push_back({{"logits", result.logits},
                               {"top_class", result.top_class},
                               {"top_score", result.top_score}});
            ++index;
        }
        auto recovery = [&] {
            const auto result = task->classify(original);
            if (result.logits != first_result.logits ||
                result.top_class != first_result.top_class ||
                result.top_score != first_result.top_score)
                throw std::runtime_error("ViViT state leaked after rejection");
        };
        for (int mode = 0; mode < 9; ++mode) {
            auto bad = original;
            auto altered = first[0];
            if (mode == 0)
                bad.frames.clear();
            if (mode == 1)
                bad.frames.pop_back();
            if (mode == 2)
                bad.frames.push_back(bad.frames[0]);
            if (mode == 3)
                bad.frames[0].pixels = nullptr;
            if (mode == 4)
                bad.frames[0].height = 0;
            if (mode == 5)
                --bad.frames[0].element_count;
            if (mode == 6)
                bad.frames[0].format = static_cast<trtmc::VideoFrameFormat>(99);
            if (mode == 7 || mode == 8) {
                altered[0] = mode == 7 ? std::numeric_limits<float>::quiet_NaN() : 1.1F;
                bad.frames[0].pixels = altered.data();
            }
            bool rejected = false;
            try {
                (void)task->classify(bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("ViViT accepted an invalid clip");
            recovery();
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
