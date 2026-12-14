/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cli/cli.h"
#include "cli/io.h"
#include "task_runtime.h"

#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <type_traits>
static_assert(std::is_abstract_v<trtmc::IVideoClassification>);
namespace {
void check(bool x, const char* message) {
    if (!x)
        throw std::runtime_error(message);
}
trtmc::cli::Command parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args)
        argv.push_back(s.data());
    return trtmc::cli::parse_args(static_cast<int>(argv.size()), argv.data());
}
class Video final : public trtmc::IVideoClassification {
  public:
    int calls{0};
    trtmc::ClassificationResult
    classify(const trtmc::VideoClassificationRequest& request) override {
        ++calls;
        check(request.frames.size() == 2, "frame sequence size changed");
        const auto& a = request.frames[0];
        const auto& b = request.frames[1];
        check(a.height == 1 && a.width == 1 && a.element_count == 3 &&
                  a.format == trtmc::VideoFrameFormat::kRgbFloat32,
              "frame format changed");
        check(static_cast<const float*>(a.pixels)[0] == 1 &&
                  static_cast<const float*>(a.pixels)[2] == 0 &&
                  static_cast<const float*>(b.pixels)[0] == 0 &&
                  static_cast<const float*>(b.pixels)[2] == 1,
              "frame order or RGB values changed");
        return {{-2, 3}, 1, 0.9F};
    }
};
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: test_video_classification_cli TEMP_DIR");
        const std::filesystem::path root(argv[1]);
        std::filesystem::create_directories(root);
        const auto a = (root / "first.png").string(), b = (root / "second.png").string();
        trtmc::cli::io::save_png(a, {1, 0, 0}, 1, 1);
        trtmc::cli::io::save_png(b, {0, 0, 1}, 1, 1);
        Video task;
        check(trtmc::app::uses_existing_task_runtime(task.task()),
              "video Task loader selection missing");
        const auto command =
            parse({"trtmc", "classify-video", "fixture.bundle", "--frame", a, "--frame", b});
        check(command.kind == trtmc::cli::CommandKind::kClassifyVideo &&
                  command.frames == std::vector<std::string>{a, b},
              "frame arguments reordered");
        std::ostringstream output;
        check(trtmc::cli::dispatch(command, task, output) == 0, "dispatch failed");
        const auto result = nlohmann::json::parse(output.str());
        check(result.at("logits") == std::vector<float>{-2, 3} && result.at("top_class") == 1,
              "class scores changed");
        bool rejected = false;
        try {
            std::ostringstream ignored;
            (void)trtmc::cli::dispatch(parse({"trtmc", "classify-video", "fixture.bundle"}), task,
                                       ignored);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && task.calls == 1, "empty clip reached the family");
        std::cout << "Ordered RGB frames and video classification CLI passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
