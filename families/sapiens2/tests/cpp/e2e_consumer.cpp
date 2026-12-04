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
nlohmann::json encode(const trtmc::KeypointDetectionResult& result) {
    auto instances = nlohmann::json::array();
    for (const auto& instance : result.instances) {
        auto points = nlohmann::json::array();
        for (const auto& p : instance.keypoints)
            points.push_back({{"x", p.x}, {"y", p.y}, {"score", p.score}, {"label", p.label}});
        instances.push_back({{"keypoints", points}, {"box", instance.box}});
    }
    return {{"instances", instances}, {"height", result.height}, {"width", result.width}};
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: sapiens2_e2e BUNDLE RUNTIME REQUESTS");
        auto loaded = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::IKeypointDetection*>(loaded.get());
        if (!task || std::string(task->task()) != "keypoint_detection")
            throw std::runtime_error("Sapiens2 keypoint Task missing");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        auto results = nlohmann::json::array();
        std::vector<float> first;
        trtmc::KeypointDetectionRequest original;
        nlohmann::json expected;
        for (const auto& input : requests) {
            const int h = input.at("height"), w = input.at("width");
            if (h < 2 || w < 2 || h > 8192 || w > 8192)
                throw std::invalid_argument("invalid image fixture");
            std::vector<float> pixels(static_cast<std::size_t>(h) * w * 3);
            std::ifstream source(input.at("file").get<std::string>(), std::ios::binary);
            source.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!source)
                throw std::runtime_error("cannot read image fixture");
            trtmc::KeypointDetectionRequest request{
                {pixels.data(), pixels.size()},
                h,
                w,
                input.at("regions").get<std::vector<std::array<float, 4>>>()};
            const auto result = encode(task->detect_keypoints(request));
            if (results.empty()) {
                first = pixels;
                original = request;
                original.pixels = {first.data(), first.size()};
                expected = result;
            }
            results.push_back(result);
        }
        for (int mode = 0; mode < 10; ++mode) {
            auto pixels = first;
            auto bad = original;
            bad.pixels = {pixels.data(), pixels.size()};
            if (mode == 0)
                bad.pixels = {nullptr, pixels.size()};
            if (mode == 1)
                bad.height = 1;
            if (mode == 2)
                bad.width = 8193;
            if (mode == 3)
                bad.pixels = {pixels.data(), pixels.size() - 1};
            if (mode == 4)
                pixels[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 5)
                pixels[0] = 1.1F;
            if (mode == 6)
                bad.regions.assign(17, {0, 0, 1, 1});
            if (mode == 7)
                bad.regions = {{0, 0, 0, 1}};
            if (mode == 8)
                bad.regions = {{-1, 0, 1, 1}};
            if (mode == 9)
                bad.regions = {{0, 0, static_cast<float>(bad.width + 1), 1}};
            bool rejected = false;
            try {
                (void)task->detect_keypoints(bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("Sapiens2 accepted an invalid image or region");
            if (encode(task->detect_keypoints(original)) != expected)
                throw std::runtime_error("Sapiens2 state leaked after rejection");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
