/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cli/cli.h"
#include "cli/io.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
namespace {
using nlohmann::json;
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
struct Result {
    int code;
    std::string out, error;
};
Result run(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& value : args)
        argv.push_back(value.data());
    std::ostringstream out, error;
    const auto code = trtmc::cli::run(argv.size(), argv.data(), out, error);
    return {code, out.str(), error.str()};
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        const std::filesystem::path root(argv[1]);
        const auto bundle = root / "audio-diffusion.bundle", latents = root / "audio-diffusion.f32",
                   output = root / "audio-diffusion.wav";
        const auto header = json{
            {"format", 1},
            {"family", "audio_diffusion_fixture"},
            {"task", "audio_diffusion_generation"},
            {"backend", "fake"},
            {"sections",
             json::object()}}.dump();
        {
            std::ofstream file(bundle, std::ios::binary);
            file.write("BUNDLE\x01\x00", 8);
            for (unsigned shift = 0; shift < 64; shift += 8)
                file.put(static_cast<char>((std::uint64_t(header.size()) >> shift) & 255U));
            file.write(header.data(), header.size());
        }
        {
            std::ofstream file(latents, std::ios::binary);
            const float values[]{.1F, -.2F, .3F};
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        const std::vector<std::string> base{"trtmc", "generate-audio-diffusion", bundle.string(),
                                            "--runtime-root", root.string()};
        auto invoke = [&](const std::vector<std::string>& extra) {
            auto args = base;
            args.insert(args.end(), extra.begin(), extra.end());
            return run(std::move(args));
        };
        const auto good =
            invoke({"--prompt", "tone", "--negative-prompt", "noise", "--num-steps", "3",
                    "--duration-seconds", "1.25", "--guidance-scale", "2.5", "--seed", "7",
                    "--initial-latents-raw", latents.string(), "--output", output.string()});
        check(good.code == 0, good.error.c_str());
        const auto info = json::parse(good.out);
        check(info.at("sample_rate") == 32000 && info.at("num_channels") == 2 &&
                  info.at("num_samples") == 4,
              "audio metadata changed");
        const auto audio = trtmc::cli::io::read_wav_interleaved(output.string());
        check(audio.channels == 2 && audio.sample_rate == 32000 &&
                  audio.samples == std::vector<float>{.25F, .5F, -.125F, .75F},
              "audio channels or samples changed");
        const auto defaults = invoke({"--prompt", "defaults", "--output", output.string()});
        check(defaults.code == 0, defaults.error.c_str());
        for (const auto& args : std::vector<std::vector<std::string>>{
                 {},
                 {"--output", output.string()},
                 {"--prompt", "defaults"},
                 {"--prompt", "defaults", "--output", output.string(), "--num-steps", "-1"},
                 {"--prompt", "defaults", "--output", output.string(), "--initial-latents-raw",
                  "missing.f32"},
                 {"--prompt", "defaults", "--output", output.string(), "--max-new-tokens", "1"}}) {
            const auto invalid = invoke(args);
            check(invalid.code != 0 && invalid.out.empty(),
                  "invalid audio diffusion request accepted");
        }
        std::filesystem::resize_file(latents, 256ULL * 1024ULL * 1024ULL + sizeof(float));
        const auto oversized = invoke({"--prompt", "defaults", "--output", output.string(),
                                       "--initial-latents-raw", latents.string()});
        check(oversized.code != 0 && oversized.out.empty() &&
                  oversized.error.find("exceeds the input size limit") != std::string::npos,
              "audio diffusion did not reject oversized latents at the input size check");
        std::filesystem::remove(bundle);
        std::filesystem::remove(latents);
        std::filesystem::remove(output);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
