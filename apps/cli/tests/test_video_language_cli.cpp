/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cli/cli.h"
#include "cli/io.h"

#include <cmath>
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
        const auto bundle = root / "video-language.bundle", a = root / "video-language-a.png",
                   b = root / "video-language-b.png";
        const auto h = json{{"format", 1},
                            {"family", "video_language_fixture"},
                            {"task", "video_language_generation"},
                            {"backend", "fake"},
                            {"sections", json::object()}}
                           .dump();
        {
            std::ofstream out(bundle, std::ios::binary);
            out.write("BUNDLE\x01\x00", 8);
            for (unsigned shift = 0; shift < 64; shift += 8)
                out.put(static_cast<char>((std::uint64_t(h.size()) >> shift) & 255U));
            out.write(h.data(), h.size());
        }
        trtmc::cli::io::save_png(a.string(), {1, 0, 0}, 1, 1);
        trtmc::cli::io::save_png(b.string(), {0, 0, 1}, 1, 1);
        const std::vector<std::string> base{"trtmc",          "describe-video", bundle.string(),
                                            "--runtime-root", root.string(),    "--prompt",
                                            "ordered"};
        auto invoke = [&](std::vector<std::string> extra) {
            auto args = base;
            args.insert(args.end(), extra.begin(), extra.end());
            return run(std::move(args));
        };
        const auto result = invoke({"--frame",
                                    a.string(),
                                    "--frame",
                                    b.string(),
                                    "--max-new-tokens",
                                    "7",
                                    "--temperature",
                                    "0.5",
                                    "--top-k",
                                    "9",
                                    "--top-p",
                                    "0.75",
                                    "--min-p",
                                    "0.1",
                                    "--seed",
                                    "42",
                                    "--repetition-penalty",
                                    "1.2",
                                    "--use-chat-template",
                                    "true",
                                    "--generation-mode",
                                    "chat",
                                    "--system-prompt",
                                    "system"});
        check(result.code == 0, result.error.c_str());
        const auto value = json::parse(result.out),
                   text = json::parse(value.at("text").get<std::string>());
        check(value.at("token_ids") == json::array({17, 23}), "token IDs lost");
        check(text.at("prompt") == "ordered" &&
                  text.at("frames") ==
                      json::array({json::array({1, 0, 0}), json::array({0, 0, 1})}),
              "frame pixels/order lost");
        check(text.at("max_new_tokens") == 7 && text.at("temperature") == 0.5 &&
                  text.at("top_k") == 9 && text.at("top_p") == 0.75 &&
                  std::abs(text.at("min_p").get<float>() - 0.1F) < 1e-7 && text.at("seed") == 42 &&
                  std::abs(text.at("repetition_penalty").get<float>() - 1.2F) < 1e-7 &&
                  text.at("use_chat_template") == true && text.at("generation_mode") == "chat" &&
                  text.at("system_prompt") == "system",
              "generation configuration lost");
        const auto reversed = invoke({"--frame", b.string(), "--frame", a.string()});
        check(reversed.code == 0, "reverse request failed");
        const auto reverse = json::parse(json::parse(reversed.out).at("text").get<std::string>());
        check(reverse.at("frames")[0] == text.at("frames")[1] &&
                  reverse.at("frames")[1] == text.at("frames")[0],
              "reversed frame order lost");
        check(reverse.at("max_new_tokens") == 128, "default token bound changed");
        const auto single = invoke({"--frame", a.string()});
        check(single.code == 0, single.error.c_str());
        const auto single_frame =
            json::parse(json::parse(single.out).at("text").get<std::string>());
        check(single_frame.at("frames") == json::array({json::array({1, 0, 0})}),
              "single-frame request did not reach the loaded task");
        for (const auto& extra : std::vector<std::vector<std::string>>{
                 {},
                 {"--frame", "missing.png"},
                 {"--frame", a.string(), "--top-p", "1.1"},
                 {"--frame", a.string(), "--image", b.string()},
                 {"--frame", a.string(), "--task", "text_generation"}}) {
            const auto invalid = invoke(extra);
            check(invalid.code != 0 && invalid.out.empty(), "invalid command accepted");
        }
        std::filesystem::remove(bundle);
        std::filesystem::remove(a);
        std::filesystem::remove(b);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
