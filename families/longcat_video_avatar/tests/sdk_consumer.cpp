/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Public C++17 SDK consumer for LongCat-Video-Avatar 1.6 E2E. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <trtmc/video.hpp>
#include <vector>

namespace {

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Failed to open input file: " + path);
    const auto sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz))
        throw std::runtime_error("Failed to read input file: " + path);
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 12 && argc != 13) {
        std::cerr << "Expected 11 or 12 arguments, got " << (argc - 1) << "\n";
        return 2;
    }
    try {
        const std::string bundle_path = argv[1];
        const auto img_bytes = read_file(argv[2]);
        const std::uint32_t img_w = static_cast<std::uint32_t>(std::stoul(argv[3]));
        const std::uint32_t img_h = static_cast<std::uint32_t>(std::stoul(argv[4]));
        const auto aud_bytes = read_file(argv[5]);
        const std::uint32_t sample_rate = static_cast<std::uint32_t>(std::stoul(argv[6]));
        const std::string prompt = argv[7];
        const std::int64_t steps = std::stoll(argv[8]);
        const std::int64_t seed = std::stoll(argv[9]);
        const double fps = std::stod(argv[10]);
        const std::string out_path = argv[11];
        const std::string runtime_root = (argc == 13) ? std::string(argv[12]) : std::string();

        auto result = [&]() -> trtmc::VideoGenerationResult {
            trtmc::LoadOptions load_opts;
            if (!runtime_root.empty())
                load_opts.runtime_root = runtime_root;
            auto model = trtmc::Model::load(bundle_path, load_opts);
            trtmc::Config cfg;
            cfg.add("seed", seed);
            cfg.add("num_steps", steps);
            cfg.add("fps", fps);

            trtmc::AudioView audio{
                trtmc::Span<const float>(reinterpret_cast<const float*>(aud_bytes.data()),
                                         aud_bytes.size() / sizeof(float)),
                sample_rate,
                1U,
            };
            trtmc::ImageInput image(
                trtmc::Span<const std::uint8_t>(img_bytes.data(), img_bytes.size()), img_h, img_w,
                3U);
            trtmc::AudioImageTextToVideoRequest req{audio, image, prompt, {}};
            return model.task<trtmc::AudioImageTextToVideo>().run(req, cfg);
        }(); // Destroy model before reading result to verify result ownership independence.

        const auto frames = result.frames();
        if (frames.empty())
            throw std::runtime_error("VideoGenerationResult returned 0 frames");
        const std::uint32_t h = frames[0].height;
        const std::uint32_t w = frames[0].width;
        const std::uint32_t ch = frames[0].channels;
        const std::size_t frame_elems =
            static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * ch;
        std::vector<std::uint8_t> buf(frame_elems);

        std::ofstream out(out_path, std::ios::binary);
        for (const auto& f : frames) {
            if (f.height != h || f.width != w || f.channels != ch) {
                throw std::runtime_error(
                    "VideoGenerationResult returned inconsistent frame geometry");
            }
            for (std::size_t i = 0; i < frame_elems; ++i) {
                const float clamped = std::clamp(f.pixels[i], 0.0F, 1.0F);
                buf[i] = static_cast<std::uint8_t>(std::lround(clamped * 255.0F));
            }
            out.write(reinterpret_cast<const char*>(buf.data()),
                      static_cast<std::streamsize>(buf.size()));
        }
        out.close();
        if (!out)
            throw std::runtime_error("Failed to write output video file");

        const auto timestamps = result.timestamps_seconds();
        std::cout << std::fixed << std::setprecision(9) << "{\"width\":" << w << ",\"height\":" << h
                  << ",\"num_frames\":" << frames.size() << ",\"channels\":" << ch
                  << ",\"conditioned_prefix_frames\":" << result.conditioned_prefix_frames()
                  << ",\"timestamps_seconds\":[";
        for (std::size_t i = 0; i < timestamps.size(); ++i) {
            if (i > 0)
                std::cout << ",";
            std::cout << timestamps[i];
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "sdk_consumer.cpp error: " << e.what() << "\n";
        return 1;
    }
}
