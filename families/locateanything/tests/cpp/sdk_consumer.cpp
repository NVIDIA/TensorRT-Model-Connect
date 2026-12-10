/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" int verify_locateanything_c(const char*, const char*, const trtmc_image_input_v1*,
                                       const char*, trtmc_i32_view, int64_t, trtmc_i32_view,
                                       trtmc_string_view);

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: test_locateanything_sdk BUNDLE RUNTIME FIXTURE");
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
        {
            auto model = trtmc::Model::load(argv[1], options);
            if (!model.supports<trtmc::ImagesTextToText>() ||
                !model.supports<trtmc::TextContinuation>())
                throw std::runtime_error("missing visual or text continuation task");
            if (row.contains("rgb")) {
                auto h = row.at("height").get<std::uint32_t>(),
                     w = row.at("width").get<std::uint32_t>();
                if (!h || !w || h > SIZE_MAX / w / 3 / sizeof(float))
                    throw std::invalid_argument("invalid RGB fixture");
                bytes.resize(static_cast<std::size_t>(h) * w * 3);
                std::ifstream rgb(row.at("rgb").get<std::string>(), std::ios::binary);
                if (!rgb.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
                    rgb.peek() != EOF)
                    throw std::runtime_error("invalid RGB input length");
                std::vector<float> floats(bytes.size());
                std::transform(bytes.begin(), bytes.end(), floats.begin(),
                               [](auto b) { return b / 255.0F; });
                const trtmc::ImageInput image{{floats.data(), floats.size()}, h, w};
                auto task = model.task<trtmc::ImagesTextToText>();
                check(task.run(
                    trtmc::ImagesTextToTextRequest::from_parts({image, trtmc::TextPart{prompt}}),
                    cfg));
                input = {bytes.data(), bytes.size(), h, w, 3, TRTMC_IMAGE_UINT8};
            } else {
                auto task = model.task<trtmc::TextContinuation>();
                check(task.run({prompt}, cfg));
                check(task.run({ids}, cfg));
            }
        }
        if (!verify_locateanything_c(argv[1], argv[2], bytes.empty() ? nullptr : &input,
                                     prompt.c_str(), {ids.data(), ids.size()}, limit,
                                     {expected.data(), expected.size()},
                                     {text.data(), text.size()}))
            throw std::runtime_error("C11 result differs from the checkpoint-tested CLI");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
