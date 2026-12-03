/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vit_mae/runtime/image_preprocess.h"
#include "trtmc/bundle.h"
#include "trtmc/features.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: vit_mae_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_DIRECTORY");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::ImageToTokenFeatures>();
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("runtime.json");
        const auto metadata = nlohmann::json::parse(data.begin(), data.end());
        trtmc::VitMaePreprocessConfig preprocess;
        preprocess.input_image_h = preprocess.input_image_w = metadata.at("image_size");
        preprocess.image_mean = metadata.at("image_mean").get<std::vector<float>>();
        preprocess.image_std = metadata.at("image_std").get<std::vector<float>>();
        preprocess.resample =
            static_cast<trtmc::VitMaeResample>(metadata.at("resample").get<int>());
        auto bicubic = preprocess;
        bicubic.resample = trtmc::VitMaeResample::kBicubic;
        bool rejected_bicubic = false;
        try {
            trtmc::validate_vit_mae_preprocess(bicubic);
        } catch (const std::invalid_argument& error) {
            rejected_bicubic =
                std::string_view(error.what()) == "vit_mae resample must be bilinear (2)";
        }
        if (!rejected_bicubic)
            throw std::runtime_error("ViT-MAE accepted bicubic bundle metadata");
        const auto dimension = [](const nlohmann::json& value) {
            if (!value.is_number_integer())
                throw std::invalid_argument("ViT-MAE fixture dimensions must be integers");
            const auto size = value.get<std::uint64_t>();
            if (size == 0 || size > std::numeric_limits<std::int32_t>::max())
                throw std::invalid_argument("ViT-MAE fixture dimension is out of range");
            return static_cast<std::uint32_t>(size);
        };
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            auto pixels = request.at("pixels").get<std::vector<float>>();
            const auto height = dimension(request.at("height"));
            const auto width = dimension(request.at("width"));
            if (height > std::numeric_limits<std::size_t>::max() / width / 3U ||
                pixels.size() != static_cast<std::size_t>(height) * width * 3U)
                throw std::invalid_argument(
                    "ViT-MAE fixture pixel count disagrees with its dimensions");
            const auto normalized =
                trtmc::preprocess_vit_mae_image(pixels.data(), height, width, preprocess);
            std::ofstream boundary(std::string(argv[4]) + "/pixels-" +
                                       std::to_string(results.size()) + ".f32",
                                   std::ios::binary);
            boundary.write(reinterpret_cast<const char*>(normalized.data()),
                           normalized.size() * sizeof(float));
            if (!boundary)
                throw std::runtime_error("cannot save ViT-MAE preprocessing boundary");
            trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
            trtmc::Config config{{"mask_seed", request.at("mask_seed").get<std::int64_t>()}};
            auto result = task.run({image}, config);
            const auto matrix = result.features();
            nlohmann::json tokens = nlohmann::json::array();
            for (const auto& token : result.tokens())
                tokens.push_back(
                    {{"role", token.role == TRTMC_IMAGE_TOKEN_CLASS ? "class" : "patch"},
                     {"grid_row", token.grid_row},
                     {"grid_column", token.grid_column},
                     {"box", {token.x_min, token.y_min, token.x_max, token.y_max}}});
            results.push_back(
                {{"features", std::vector<float>(matrix.values.begin(), matrix.values.end())},
                 {"shape", {matrix.rows, matrix.columns}},
                 {"grid", {result.grid_rows(), result.grid_columns()}},
                 {"tokens", tokens}});
        }
        const auto& first = requests.at(0);
        auto pixels = first.at("pixels").get<std::vector<float>>();
        const auto height = first.at("height").get<std::uint32_t>();
        const auto width = first.at("width").get<std::uint32_t>();
        for (int mode = 0; mode < 5; ++mode) {
            auto corrupted = pixels;
            trtmc::Config config;
            if (mode == 0)
                config.add("mask_seed", std::int64_t{-1});
            if (mode == 1)
                config.add("mask_seed", std::int64_t{4294967296LL});
            if (mode == 2)
                corrupted[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 3)
                config.add("unknown", std::int64_t{0});
            trtmc::ImageInput image({corrupted.data(), corrupted.size()}, mode == 4 ? 0U : height,
                                    width);
            bool rejected = false;
            try {
                task.run({image}, config);
            } catch (const trtmc::Error& error) {
                const auto expected = mode == 3 ? TRTMC_INVALID_CONFIG : TRTMC_INVALID_ARGUMENT;
                if (error.code() != expected)
                    throw;
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("ViT-MAE accepted an invalid image or mask request");
        }
        std::vector<float> oversized(8193 * 3, 0.5F);
        const trtmc::ImageInput tall({oversized.data(), oversized.size()}, 8193, 1);
        bool rejected_oversized = false;
        try {
            task.run({tall});
        } catch (const trtmc::Error& error) {
            rejected_oversized = error.code() == TRTMC_INVALID_ARGUMENT &&
                                 std::string_view(error.what()).find("preprocessing limit") !=
                                     std::string_view::npos;
        }
        if (!rejected_oversized)
            throw std::runtime_error("ViT-MAE accepted an image beyond the preprocessing limit");
        trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
        auto recovered = task.run({image});
        const auto values = recovered.features().values;
        if (std::vector<float>(values.begin(), values.end()) !=
            results.at(0).at("features").get<std::vector<float>>())
            throw std::runtime_error("ViT-MAE mask state leaked after a rejected request");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
