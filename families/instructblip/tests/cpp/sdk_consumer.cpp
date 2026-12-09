/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int verify_instructblip_c(const char*, const char*, trtmc_image_input_v1, const char*,
                                     int64_t, trtmc_i32_view, trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            return 1;
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto task = trtmc::Model::load(argv[1], options).task<trtmc::ImagesTextToText>();
        std::ifstream file(argv[3]);
        auto requests = nlohmann::json::parse(file);
        auto result_array = nlohmann::json::array();
        for (const auto& r : requests) {
            const auto height = r.at("height").get<std::uint32_t>();
            const auto width = r.at("width").get<std::uint32_t>();
            const auto prompt = r.at("prompt").get<std::string>();
            const auto limit = r.at("max_new_tokens").get<std::int64_t>();
            if (!height || !width || height > 8192 || width > 8192)
                return 1;
            std::vector<float> pixels(std::size_t{height} * width * 3);
            std::ifstream data(r.at("pixels").get<std::string>(), std::ios::binary);
            if (!data.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float)))
                return 1;
            const trtmc::ImageInput image{{pixels.data(), pixels.size()}, height, width};
            const auto request =
                trtmc::ImagesTextToTextRequest::from_parts({image, trtmc::TextPart{prompt}});
            const auto result = task.run(request, {{"max_new_tokens", limit}});
            const auto ids = result.token_ids();
            const auto text = result.text();
            if (result.prefill_ms() <= 0 || (ids.size() > 1 && result.decode_ms() <= 0))
                return 1;
            if (!verify_instructblip_c(argv[1], argv[2], image.wire, prompt.c_str(), limit,
                                       {ids.data(), ids.size()}, {text.data(), text.size()}))
                return 1;
            result_array.push_back(
                {{"text", text}, {"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())}});
        }
        std::cout << result_array.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
