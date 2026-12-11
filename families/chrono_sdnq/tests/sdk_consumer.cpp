/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/image.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        std::vector<std::vector<uint8_t>> pixels;
        for (const auto& path : input.at("images")) {
            std::ifstream stream(path.get<std::string>(), std::ios::binary);
            if (!stream)
                throw std::runtime_error("cannot read input image");
            pixels.emplace_back(std::istreambuf_iterator<char>(stream),
                                std::istreambuf_iterator<char>());
        }
        trtmc::ImagesTextToImageEditRequest request;
        for (const auto& image : pixels)
            request.images.emplace_back(trtmc::Span<const uint8_t>{image.data(), image.size()}, 224,
                                        224, 3);
        request.prompt = input.at("prompt").get<std::string>();
        std::vector<float> latents;
        if (input.contains("initial_latents"))
            latents = input.at("initial_latents").get<std::vector<float>>();
        request.initial_latents = {latents.data(), latents.size()};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto result = model.task<trtmc::ImagesTextToImageEdit>().run(
            request, {{"seed", input.at("seed").get<int64_t>()},
                      {"num_steps", input.at("num_steps").get<int64_t>()},
                      {"guidance_scale", input.at("guidance_scale").get<double>()}});
        auto values = result.pixels();
        std::ofstream raw(std::string(argv[4]) + ".f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        std::ofstream(argv[4]) << nlohmann::json{
            {"height", result.height()},
            {"width", result.width()},
            {"channels",
             result.channels()}}.dump();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
