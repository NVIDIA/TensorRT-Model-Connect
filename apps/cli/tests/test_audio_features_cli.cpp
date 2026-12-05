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
static_assert(std::is_abstract_v<trtmc::IAudioFeatureExtractor>);
namespace {
void check(bool x, const char* message) {
    if (!x)
        throw std::runtime_error(message);
}
class Features final : public trtmc::IAudioFeatureExtractor {
  public:
    trtmc::AudioFeatureResult extract(const trtmc::AudioFeatureRequest& r) override {
        check(r.sample_rate == 8000 && r.channels == 2 && r.samples.size() == 4,
              "PCM format or scalar sample count changed");
        check(r.samples[0] == 0.25F && r.samples[1] == -0.5F && r.samples[2] == 0.5F &&
                  r.samples[3] == -0.25F,
              "interleaved PCM values changed");
        return {{1, 2, 3, 4, 5, 6}, 2, 3, 8000, 2};
    }
};
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: test_audio_features_cli TEMP_DIR");
        const std::filesystem::path root(argv[1]);
        std::filesystem::create_directories(root);
        const auto path = (root / "input.wav").string();
        trtmc::cli::io::write_wav({{0.25F, -0.5F, 0.5F, -0.25F}, 4, 8000, 2}, path);
        std::vector<std::string> args = {"trtmc", "extract-audio-features", "fixture.bundle",
                                         "--input", path};
        std::vector<char*> pointers;
        for (auto& a : args)
            pointers.push_back(a.data());
        const auto command =
            trtmc::cli::parse_args(static_cast<int>(pointers.size()), pointers.data());
        check(command.kind == trtmc::cli::CommandKind::kExtractAudioFeatures,
              "audio feature command missing");
        Features task;
        check(trtmc::app::uses_existing_task_runtime(task.task()),
              "audio feature loader selection missing");
        std::ostringstream output;
        check(trtmc::cli::dispatch(command, task, output) == 0, "audio feature dispatch failed");
        const auto result = nlohmann::json::parse(output.str());
        check(result.at("features") == std::vector<float>{1, 2, 3, 4, 5, 6} &&
                  result.at("frames") == 2 && result.at("dim") == 3 &&
                  result.at("sample_rate") == 8000 && result.at("hop_length") == 2,
              "feature shape or timing changed");
        std::cout << "Audio feature PCM, channels, dimensions and sample stride passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
