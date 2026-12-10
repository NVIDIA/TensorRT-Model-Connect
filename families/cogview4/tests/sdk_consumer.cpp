/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Public C++17 SDK consumer for the CogView4 end-to-end test.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <trtmc/image.hpp>
#include <vector>

namespace {

std::vector<float> read_floats(const char* path) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
    if (!file || bytes.empty() || bytes.size() % sizeof(float) != 0)
        throw std::runtime_error("LATENTS_F32 must be a non-empty float32 file");
    std::vector<float> values(bytes.size() / sizeof(float));
    std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char*>(values.data()));
    return values;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[3]) == "--load-only") {
        try {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], options);
            const auto task = model.task<trtmc::TextToImage>();
            const auto fields = task.config_fields();
            if (fields.empty())
                throw std::runtime_error("CogView4 reported no Config fields");
            std::cout << "{\"task\":\"text_to_image\",\"loaded\":true}\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc != 9) {
        std::cerr << "Usage: " << argv[0]
                  << " BUNDLE RUNTIME_ROOT (--load-only | PROMPT NEGATIVE_PROMPT LATENTS_F32 "
                     "NUM_STEPS CFG_SCALE SEED)\n";
        return 2;
    }
    try {
        static_assert(sizeof(float) == 4, "latents and pixels use float32");
        const std::string steps_text(argv[6]);
        std::size_t consumed = 0;
        const auto steps = std::stoll(steps_text, &consumed);
        if (consumed != steps_text.size() || steps < 1)
            throw std::invalid_argument("NUM_STEPS must be a positive integer");

        const std::string cfg_text(argv[7]);
        std::size_t cfg_consumed = 0;
        const double cfg_scale = std::stod(cfg_text, &cfg_consumed);
        if (cfg_consumed != cfg_text.size())
            throw std::invalid_argument("CFG_SCALE must be a number");

        const std::string seed_text(argv[8]);
        std::size_t seed_consumed = 0;
        const auto seed = std::stoll(seed_text, &seed_consumed);
        if (seed_consumed != seed_text.size() || seed < 0)
            throw std::invalid_argument("SEED must be a non-negative integer");

        auto latents = read_floats(argv[5]);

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
                throw std::runtime_error("CogView4 must declare integer Config field num_steps");
            trtmc::Config config;
            config.add("num_steps", static_cast<std::int64_t>(steps));
            config.add("cfg_scale", cfg_scale);
            config.add("negative_prompt", std::string_view{argv[4]});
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

        std::cout << "{\"task\":\"text_to_image\",\"height\":" << result.height()
                  << ",\"width\":" << result.width() << ",\"channels\":" << result.channels()
                  << "}\n";
        std::cout.write(reinterpret_cast<const char*>(pixels.data()),
                        static_cast<std::streamsize>(pixels.size() * sizeof(float)));
        std::cout.flush();
        if (!std::cout)
            throw std::runtime_error("failed to write image output to stdout");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
