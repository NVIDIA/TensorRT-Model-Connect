/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int verify_ltx_video_c(const char*, const char*, const char*, trtmc_f32_view,
                                  const trtmc_config_view_v1*, unsigned, unsigned, unsigned, double,
                                  const char*);
namespace {
std::vector<float> read_latents(const std::string& path) {
    if (path.empty())
        return {};
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size % sizeof(float))
        throw std::runtime_error("invalid latent fixture");
    std::vector<float> output(static_cast<std::size_t>(size) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(output.data()), size))
        throw std::runtime_error("short latent fixture");
    return output;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "usage: test_ltx_video_sdk c|cpp BUNDLE RUNTIME FIXTURE OUTPUT");
        std::ifstream file(argv[4]);
        const auto row = nlohmann::json::parse(file);
        const auto prompt = row.at("prompt").get<std::string>();
        const auto latents = read_latents(row.value("latents", std::string{}));
        const auto h = row.at("height").get<unsigned>(), w = row.at("width").get<unsigned>(),
                   frames = row.at("frames").get<unsigned>();
        const double fps = row.at("fps");
        trtmc::Config cfg{{"seed", row.at("seed").get<int64_t>()},
                          {"num_steps", row.at("steps").get<int64_t>()},
                          {"guidance_scale", row.at("guidance").get<double>()}};
        if (std::string(argv[1]) == "c") {
            const auto entries = cfg.c_entries();
            const auto config = entries.view();
            if (!verify_ltx_video_c(argv[2], argv[3], prompt.c_str(),
                                    {latents.data(), latents.size()}, &config, frames, h, w, fps,
                                    argv[5]))
                throw std::runtime_error("C11 LTX video contract failed");
            return 0;
        }
        if (std::string(argv[1]) != "cpp")
            throw std::invalid_argument("unknown SDK language");
        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[3];
            auto model = trtmc::Model::load(argv[2], options);
            if (model.supports<trtmc::TextToImage>() != (frames == 1))
                throw std::runtime_error("incorrect single-frame capability");
            auto task = model.task<trtmc::TextToVideo>();
            auto invalid = cfg;
            invalid.add("width", static_cast<int64_t>(w) + 1);
            bool rejected = false;
            try {
                (void)task.run({prompt, {latents.data(), latents.size()}}, invalid);
            } catch (const trtmc::Error& e) {
                rejected = e.code() == TRTMC_INVALID_CONFIG;
            }
            if (!rejected)
                throw std::runtime_error("mismatched width did not return INVALID_CONFIG");
            auto video = task.run({prompt, {latents.data(), latents.size()}}, cfg);
            if (frames == 1) {
                auto image = model.task<trtmc::TextToImage>().run(
                    {prompt, {latents.data(), latents.size()}}, cfg);
                const auto& frame = video.frames()[0];
                if (image.width() != w || image.height() != h || image.channels() != 3 ||
                    image.pixels().size() != frame.pixel_count ||
                    !std::equal(image.pixels().begin(), image.pixels().end(), frame.pixels))
                    throw std::runtime_error("image differs from the one-frame video");
            }
            return video;
        }();
        const auto video = result.frames();
        const auto time = result.timestamps_seconds();
        if (video.size() != frames || time.size() != frames ||
            result.conditioned_prefix_frames() != 0)
            throw std::runtime_error("LTX returned an incorrect frame count");
        std::ofstream output(argv[5], std::ios::binary);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        for (std::size_t i = 0; i < video.size(); ++i) {
            const auto& frame = video[i];
            if (frame.height != h || frame.width != w || frame.channels != 3 ||
                frame.pixel_count != std::size_t{h} * w * 3 || !frame.pixels ||
                !std::isfinite(time[i]) || std::fabs(time[i] - i / fps) > 1e-12)
                throw std::runtime_error("LTX frame shape or timestamp mismatch");
            for (size_t j = 0; j < frame.pixel_count; ++j)
                if (!(frame.pixels[j] >= 0 && frame.pixels[j] <= 1))
                    throw std::runtime_error("invalid LTX RGB pixel");
            output.write(reinterpret_cast<const char*>(frame.pixels),
                         frame.pixel_count * sizeof(float));
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
