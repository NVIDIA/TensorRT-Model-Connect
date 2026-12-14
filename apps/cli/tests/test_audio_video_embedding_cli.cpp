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
    for (auto& arg : args)
        argv.push_back(arg.data());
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
        const auto model = root / "av-embedding.bundle", a = root / "av-embedding-a.png",
                   b = root / "av-embedding-b.png", audio = root / "av-embedding.wav";
        const auto header = json{
            {"format", 1},
            {"family", "audio_video_embedding_fixture"},
            {"task", "audio_video_text_embedding"},
            {"backend", "fake"},
            {"sections",
             json::object()}}.dump();
        {
            std::ofstream output(model, std::ios::binary);
            output.write("BUNDLE\x01\x00", 8);
            for (unsigned shift = 0; shift < 64; shift += 8)
                output.put(static_cast<char>((std::uint64_t(header.size()) >> shift) & 255U));
            output.write(header.data(), header.size());
        }
        trtmc::cli::io::save_png(a.string(), {1, 0, 0}, 1, 1);
        trtmc::cli::io::save_png(b.string(), {0, 0, 1}, 1, 1);
        trtmc::AudioResult signal;
        signal.samples = {0.25F, -0.125F, 0.75F};
        signal.num_samples = 3;
        signal.sample_rate = 48000;
        signal.num_channels = 1;
        trtmc::cli::io::write_wav(signal, audio.string());
        const std::vector<std::string> base{"trtmc", "embed-av", model.string(), "--runtime-root",
                                            root.string()};
        auto invoke = [&](const std::vector<std::string>& extra) {
            auto args = base;
            args.insert(args.end(), extra.begin(), extra.end());
            return run(std::move(args));
        };
        const auto text = invoke({"--text", "a text"});
        check(text.code == 0, text.error.c_str());
        const auto tv = json::parse(text.out);
        check(tv.at("dim") == 2 && tv.at("values") == json::array({6, 0.5}),
              "text embedding contract lost");
        const auto av =
            invoke({"--audio", audio.string(), "--frame", a.string(), "--frame", b.string()});
        check(av.code == 0, av.error.c_str());
        const auto value = json::parse(av.out);
        check(value.at("dim") == 5 && value.at("values") == json::array({3, 48000, 0.25, 1, 0}),
              "audio samples, rate or frame order lost");
        const auto reverse =
            invoke({"--audio", audio.string(), "--frame", b.string(), "--frame", a.string()});
        check(reverse.code == 0, "reverse failed");
        check(json::parse(reverse.out).at("values") == json::array({3, 48000, 0.25, 0, 1}),
              "reversed frame order lost");
        for (const auto& extra : std::vector<std::vector<std::string>>{
                 {},
                 {"--audio", audio.string()},
                 {"--frame", a.string()},
                 {"--text", "a text", "--frame", a.string()},
                 {"--text", "a text", "--audio", audio.string()},
                 {"--audio", audio.string(), "--frame", "missing.png"},
                 {"--text", "a text", "--task", "embedding"},
                 {"--prompt", "unsupported"}}) {
            const auto invalid = invoke(extra);
            check(invalid.code != 0 && invalid.out.empty(), "invalid request accepted");
        }
        for (const auto& path : {model, a, b, audio})
            std::filesystem::remove(path);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
