/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int dinov3_same_features(const trtmc_image_token_and_pooled_features_view_v1*,
                                    const trtmc_image_token_and_pooled_features_view_v1*);
extern "C" int dinov3_check_c(const char*, const char*, trtmc_image_input_v1,
                              const trtmc_image_token_and_pooled_features_view_v1*);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_dinov3_sdk BUNDLE RUNTIME FIXTURE");
        std::ifstream input(argv[3]);
        const auto row = nlohmann::json::parse(input);
        const auto h = row.at("height").get<std::uint32_t>(),
                   w = row.at("width").get<std::uint32_t>();
        if (!h || !w || h > SIZE_MAX / w / 3 / sizeof(float))
            throw std::invalid_argument("invalid fixture image dimensions");
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(h) * w * 3);
        std::ifstream pixels(row.at("rgb").get<std::string>(), std::ios::binary);
        if (!pixels.read(reinterpret_cast<char*>(rgb.data()), rgb.size()) || pixels.peek() != EOF)
            throw std::runtime_error("invalid fixture byte count");
        const auto hidden = row.at("last_hidden_state").get<std::vector<float>>();
        const auto pooled = row.at("pooler_output").get<std::vector<float>>();
        const auto side = row.at("grid").get<std::uint32_t>(),
                   regs = row.at("registers").get<std::uint32_t>();
        const auto width = pooled.size();
        const auto n = std::uint64_t{1} + regs + std::uint64_t{side} * side;
        if (!side || !width || n > SIZE_MAX / width || n * width != hidden.size())
            throw std::invalid_argument("invalid fixture feature dimensions");
        std::vector<trtmc_image_feature_token_v1> tokens;
        const bool conv = row.at("convnext").get<bool>();
        const std::string pooling = conv ? "global_average" : "class_token";
        tokens.push_back({static_cast<std::uint32_t>(conv ? TRTMC_IMAGE_TOKEN_GLOBAL_POOLED
                                                          : TRTMC_IMAGE_TOKEN_CLASS),
                          0, 0, 0, 0, 0, 0});
        for (std::uint32_t i = 0; i < regs; ++i)
            tokens.push_back({TRTMC_IMAGE_TOKEN_REGISTER, 0, 0, 0, 0, 0, 0});
        for (std::uint32_t y = 0; y < side; ++y)
            for (std::uint32_t x = 0; x < side; ++x)
                tokens.push_back({TRTMC_IMAGE_TOKEN_PATCH, y, x, static_cast<float>(x) / side,
                                  static_cast<float>(y) / side, static_cast<float>(x + 1) / side,
                                  static_cast<float>(y + 1) / side});
        const trtmc_image_token_and_pooled_features_view_v1 expected = {
            {{hidden.data(), hidden.size(), n, width}, tokens.data(), tokens.size(), side, side},
            {pooled.data(), width, {pooling.data(), pooling.size()}, {"none", 4}}};
        auto result = [&] {
            std::vector<float> normalized(rgb.size());
            std::transform(rgb.begin(), rgb.end(), normalized.begin(),
                           [](auto value) { return value / 255.0F; });
            trtmc::LoadOptions opts;
            opts.runtime_root = argv[2];
            auto model = trtmc::Model::load(argv[1], opts);
            auto task = model.task<trtmc::ImageToTokenAndPooledFeatures>();
            return task.run({trtmc::ImageInput{{normalized.data(), normalized.size()}, h, w}});
        }();
        if (!dinov3_same_features(&result.wire_view(), &expected))
            throw std::runtime_error("C++ feature values, geometry or semantics differ");
        if (!dinov3_check_c(argv[1], argv[2], {rgb.data(), rgb.size(), h, w, 3, TRTMC_IMAGE_UINT8},
                            &expected))
            throw std::runtime_error("C feature values, geometry or semantics differ");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
