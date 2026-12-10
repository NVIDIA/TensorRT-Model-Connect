/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for the DiT end-to-end test.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <trtmc/image.hpp>
#include <vector>

namespace {

std::vector<float> read_floats(const char* path, std::size_t expected_count) {
    if (expected_count == 0 || expected_count > 16U * 1024U * 1024U)
        throw std::invalid_argument("LATENT_COUNT out of range");
    const std::size_t expected_bytes = expected_count * sizeof(float);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("unable to open LATENTS_F32");
    const auto end_pos = file.tellg();
    if (end_pos <= 0 || static_cast<std::uint64_t>(end_pos) != expected_bytes)
        throw std::runtime_error("LATENTS_F32 byte size must match LATENT_COUNT float32 values");
    file.seekg(0, std::ios::beg);
    std::vector<float> values(expected_count);
    file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(expected_bytes));
    if (!file || static_cast<std::size_t>(file.gcount()) != expected_bytes)
        throw std::runtime_error("short read from LATENTS_F32");
    return values;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT PROMPT LATENTS_F32 LATENT_COUNT NUM_STEPS"
                     " GUIDANCE_SCALE SEED\n";
        return 2;
    }
    try {
        static_assert(sizeof(float) == 4, "latents and pixels use float32");
        const std::string count_text(argv[5]);
        std::size_t consumed = 0;
        const auto latent_count = std::stoull(count_text, &consumed);
        if (consumed != count_text.size() || latent_count == 0 ||
            latent_count > 16U * 1024U * 1024U)
            throw std::invalid_argument("LATENT_COUNT out of range");

        const std::string steps_text(argv[6]);
        consumed = 0;
        const auto steps = std::stoll(steps_text, &consumed);
        if (consumed != steps_text.size() || steps < 1)
            throw std::invalid_argument("NUM_STEPS must be a positive integer");

        const std::string scale_text(argv[7]);
        consumed = 0;
        const double guidance_scale = std::stod(scale_text, &consumed);
        if (consumed != scale_text.size())
            throw std::invalid_argument("GUIDANCE_SCALE must be a number");

        const std::string seed_text(argv[8]);
        consumed = 0;
        const auto seed = std::stoll(seed_text, &consumed);
        if (consumed != seed_text.size() || seed < 0)
            throw std::invalid_argument("SEED must be a non-negative integer");

        auto latents = read_floats(argv[4], static_cast<std::size_t>(latent_count));

        auto result = [&] {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::TextToImage>();
            const auto fields = task.config_fields();
            const bool declares_steps =
                std::any_of(fields.begin(), fields.end(), [](const trtmc::ConfigField& field) {
                    return field.name == "num_steps" && field.kind == trtmc::ConfigKind::I64;
                });
            if (!declares_steps)
                throw std::runtime_error("DiT must declare integer Config field num_steps");

            trtmc::Config config;
            config.add("num_steps", static_cast<std::int64_t>(steps));
            config.add("guidance_scale", guidance_scale);
            config.add("seed", static_cast<std::int64_t>(seed));
            return task.run({argv[3], {latents.data(), latents.size()}}, config);
        }();
        latents.clear();
        latents.shrink_to_fit();

        const auto pixels = result.pixels();
        const auto expected =
            static_cast<std::uint64_t>(result.height()) * result.width() * result.channels();
        if (pixels.empty() || result.channels() != 3 || pixels.size() != expected)
            throw std::runtime_error("image result does not describe one RGB HWC image");

        std::FILE* raw_out = std::fopen("sdk_cpp.f32", "wbx");
        if (raw_out == nullptr)
            throw std::runtime_error("failed to exclusively create sdk_cpp.f32");
        const auto written = std::fwrite(pixels.data(), sizeof(float),
                                         static_cast<std::size_t>(pixels.size()), raw_out);
        const int close_rc = std::fclose(raw_out);
        if (written != static_cast<std::size_t>(pixels.size()) || close_rc != 0)
            throw std::runtime_error("failed to write sdk_cpp.f32");

        std::cout << "{\"task\":\"text_to_image\",\"height\":" << result.height()
                  << ",\"width\":" << result.width() << ",\"channels\":" << result.channels()
                  << "}\n";
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write result shape");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
