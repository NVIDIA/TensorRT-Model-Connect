/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cli/cli.h"
#include "cli/io.h"
#include "task_runtime.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <type_traits>
static_assert(std::is_abstract_v<trtmc::IKeypointDetection>);
namespace {
void check(bool x, const char* message) {
    if (!x)
        throw std::runtime_error(message);
}
class Points final : public trtmc::IKeypointDetection {
  public:
    trtmc::KeypointDetectionResult
    detect_keypoints(const trtmc::KeypointDetectionRequest& r) override {
        check(r.height == 2 && r.width == 2 && r.pixels.size() == 12 && r.pixels[0] == 1.F,
              "source image changed");
        check(r.regions == std::vector<std::array<float, 4>>{{0, 0, 1, 2}, {1, 0, 1, 2}},
              "region coordinates or ordering changed");
        return {
            {{{{0.25F, 0.5F, 0.9F, 7}}, {0, 0, 1, 2}}, {{{1.5F, 0.75F, 0.8F, 9}}, {1, 0, 2, 2}}},
            2,
            2};
    }
};
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: test_keypoint_cli TEMP_DIR");
        const std::filesystem::path root(argv[1]);
        std::filesystem::create_directories(root);
        const auto image = (root / "image.png").string();
        const auto regions = (root / "regions.json").string();
        trtmc::cli::io::save_png(image, {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1}, 2, 2);
        {
            std::ofstream file(regions);
            file << "[[0,0,1,2],[1,0,1,2]]";
        }
        std::vector<std::string> args = {"trtmc", "detect-keypoints", "fixture.bundle", "--image",
                                         image,   "--regions",        regions};
        std::vector<char*> pointers;
        for (auto& a : args)
            pointers.push_back(a.data());
        const auto command =
            trtmc::cli::parse_args(static_cast<int>(pointers.size()), pointers.data());
        check(command.kind == trtmc::cli::CommandKind::kDetectKeypoints,
              "keypoint command missing");
        Points task;
        check(trtmc::app::uses_existing_task_runtime(task.task()),
              "keypoint loader selection missing");
        std::ostringstream output;
        check(trtmc::cli::dispatch(command, task, output) == 0, "keypoint dispatch failed");
        const auto result = nlohmann::json::parse(output.str());
        check(result.at("height") == 2 && result.at("width") == 2 &&
                  result.at("instances").size() == 2,
              "instance geometry changed");
        check(result["instances"][0]["keypoints"][0]["x"] == 0.25F &&
                  result["instances"][0]["keypoints"][0]["label"] == 7 &&
                  result["instances"][1]["box"] == std::array<float, 4>{1, 0, 2, 2},
              "source-space points, labels or boxes changed");
        std::cout << "Keypoint image, region order, labels, coordinates and boxes passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
