/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#define STBI_ONLY_JPEG
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" int verify_internvl_c(const char*, const char*, const trtmc_image_input_v1*, const char*,
                                 trtmc_i32_view, int64_t, trtmc_i32_view, trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: test_internvl_sdk BUNDLE RUNTIME FIXTURE c|cpp");
        std::ifstream file(argv[3]);
        const auto row = nlohmann::json::parse(file);
        const auto prompt = row.at("prompt").get<std::string>();
        const auto expected = row.at("token_ids").get<std::vector<std::int32_t>>();
        const auto text = row.at("text").get<std::string>();
        const auto limit = row.at("max_new_tokens").get<std::int64_t>();
        const auto ids = row.value("source_ids", std::vector<std::int32_t>{});
        const trtmc::Config cfg{{"max_new_tokens", limit}, {"temperature", 1.0}};
        std::vector<std::uint8_t> bytes;
        trtmc_image_input_v1 input{};
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto check = [&](const auto& result) {
            const auto got = result.token_ids();
            if (!std::equal(got.begin(), got.end(), expected.begin(), expected.end()) ||
                result.text() != text)
                throw std::runtime_error("C++ result differs from the checkpoint-tested CLI");
        };
        if (row.contains("image")) {
            const auto image_path = row.at("image").get<std::string>();
            int w = 0, h = 0, channels = 0;
            // The public clients and CLI must receive the same RGB raster from the catalog
            // JPEG.
            if (!stbi_info(image_path.c_str(), &w, &h, &channels) || w <= 0 || h <= 0 ||
                static_cast<int64_t>(w) * h > 1024 * 1024)
                throw std::invalid_argument("invalid checkpoint JPEG fixture");
            const auto width = static_cast<uint32_t>(w), height = static_cast<uint32_t>(h);
            std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> raster(
                stbi_load(image_path.c_str(), &w, &h, &channels, 3), stbi_image_free);
            if (!raster || static_cast<uint32_t>(w) != width || static_cast<uint32_t>(h) != height)
                throw std::runtime_error("failed to read the checkpoint JPEG fixture");
            bytes.assign(raster.get(), raster.get() + static_cast<std::size_t>(width) * height * 3);
            input = {bytes.data(), bytes.size(), height, width, 3, TRTMC_IMAGE_UINT8};
        }
        const std::string language = argv[4];
        if (language == "cpp") {
            auto model = trtmc::Model::load(argv[1], options);
            if (!model.supports<trtmc::ImagesTextToText>() ||
                !model.supports<trtmc::TextContinuation>())
                throw std::runtime_error("missing InternVL image or text Task");
            if (!bytes.empty()) {
                std::vector<float> floats(bytes.size());
                std::transform(bytes.begin(), bytes.end(), floats.begin(),
                               [](auto b) { return b / 255.0F; });
                const trtmc::ImageInput image{
                    {floats.data(), floats.size()}, input.height, input.width};
                check(model.task<trtmc::ImagesTextToText>().run(
                    trtmc::ImagesTextToTextRequest::from_parts({image, trtmc::TextPart{prompt}}),
                    cfg));
            } else {
                auto task = model.task<trtmc::TextContinuation>();
                check(task.run({prompt}, cfg));
                check(task.run({ids}, cfg));
            }
            return 0;
        }
        if (language != "c")
            throw std::invalid_argument("unknown SDK language");
        if (!verify_internvl_c(argv[1], argv[2], bytes.empty() ? nullptr : &input, prompt.c_str(),
                               {ids.data(), ids.size()}, limit, {expected.data(), expected.size()},
                               {text.data(), text.size()}))
            throw std::runtime_error("C11 result differs from the checkpoint-tested CLI");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
