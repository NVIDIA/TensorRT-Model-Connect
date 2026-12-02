/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/trtmc.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <fstream>
#include <iostream>
#include <memory>
#include <stb_image.h>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 7)
            throw std::invalid_argument(
                "usage: marigold_sdk BUNDLE RUNTIME_ROOT INPUT LATENTS STEPS OUT_PREFIX");
        int width, height, channels;
        if (!stbi_info(argv[3], &width, &height, &channels) || width < 64 || width > 768 ||
            height < 64 || height > 768 || width % 64 || height % 64 || channels != 3)
            throw std::invalid_argument("Invalid Marigold SDK input geometry");
        std::unique_ptr<std::uint8_t, decltype(&stbi_image_free)> pixels(
            stbi_load(argv[3], &width, &height, &channels, 3), stbi_image_free);
        if (!pixels)
            throw std::runtime_error("Cannot read Marigold SDK PNG");

        const auto pixels_count = static_cast<std::size_t>(width) * height;
        std::vector<float> latents(pixels_count / 8);
        const auto latent_bytes = static_cast<std::streamsize>(latents.size() * sizeof(float));
        std::ifstream input(argv[4], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(latents.data()), latent_bytes) ||
            input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Invalid Marigold SDK replay file");

        trtmc::LoadOptions load;
        load.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], load);
        const auto edit = model.task<trtmc::ImagesTextToImageEdit>();
        const trtmc::ImagesTextToImageEditRequest request{
            {trtmc::ImageInput({pixels.get(), pixels_count * 3}, height, width)},
            "",
            {latents.data(), latents.size()}};
        bool rejected_seed = false;
        try {
            edit.run(request, trtmc::Config{{"seed", 1}});
        } catch (const trtmc::Error& error) {
            rejected_seed =
                std::string_view(error.what()).find("either a seed or initial latents") !=
                std::string_view::npos;
        }
        if (!rejected_seed)
            throw std::runtime_error("Marigold accepted both a seed and replay latents");
        for (const std::string name : {"albedo", "roughness", "metallicity"}) {
            const trtmc::Config config{{"num_steps", static_cast<std::int64_t>(std::stoi(argv[5]))},
                                       {"output", name}};
            const auto result = edit.run(request, config);
            if (result.height() != static_cast<std::uint32_t>(height) ||
                result.width() != static_cast<std::uint32_t>(width) || result.channels() != 3 ||
                result.pixels().size() != 3 * pixels_count)
                throw std::runtime_error("Invalid Marigold SDK result geometry");
            std::ofstream output(std::string(argv[6]) + name + ".f32", std::ios::binary);
            output.write(reinterpret_cast<const char*>(result.pixels().data()),
                         static_cast<std::streamsize>(result.pixels().size() * sizeof(float)));
            if (!output)
                throw std::runtime_error("Cannot write Marigold SDK result");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
