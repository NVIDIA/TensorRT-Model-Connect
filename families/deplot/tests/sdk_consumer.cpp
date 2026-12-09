/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/language.hpp>

extern "C" int verify_deplot_c(const char*, const char*, trtmc_image_input_v1, const char*, int64_t,
                               trtmc_i32_view, trtmc_string_view);
namespace {
trtmc::ImagesTextToTextRequest input(const trtmc::ImageInput& image, const std::string& prompt) {
    return trtmc::ImagesTextToTextRequest::from_parts({image, trtmc::TextPart{prompt}});
}
template <class F>
void rejects(F call, trtmc_status status) {
    try {
        call();
    } catch (const trtmc::Error& error) {
        if (error.code() == status)
            return;
        throw;
    }
    throw std::runtime_error("deplot accepted an invalid request");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_deplot_sdk_cpp BUNDLE RUNTIME_ROOT REQUESTS_JSON");
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::ImagesTextToText>();
        const auto tasks = model.tasks();
        if (tasks.size() != 1 || tasks.front().id != task.kTask || tasks.front().major != 1 ||
            tasks.front().minor != 0)
            throw std::runtime_error("deplot must bind images_text_to_text v1.0");
        std::ifstream file(argv[3]);
        const auto requests = nlohmann::json::parse(file);
        nlohmann::json results = nlohmann::json::array();
        for (const auto& request : requests) {
            const auto height = request.at("height").get<std::int32_t>(),
                       width = request.at("width").get<std::int32_t>();
            const auto prompt = request.at("prompt").get<std::string>();
            if (height <= 0 || height > 8192 || width <= 0 || width > 8192)
                throw std::invalid_argument(
                    "deplot fixture dimensions outside the supported range");
            std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3);
            std::ifstream image(request.at("pixels").get<std::string>(), std::ios::binary);
            image.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!image)
                throw std::runtime_error("deplot test image is truncated");
            const auto limit = request.at("max_new_tokens").get<std::int64_t>();
            const trtmc::Config config{{"max_new_tokens", limit}};
            trtmc::ImageInput chart({pixels.data(), pixels.size()}, height, width);
            const auto result = task.run(input(chart, prompt), config);
            const auto ids = result.token_ids();
            const auto text = result.text();
            results.push_back({{"token_ids", std::vector<std::int32_t>(ids.begin(), ids.end())},
                               {"text", std::string(text)}});
            if (!verify_deplot_c(argv[1], argv[2], chart.wire, prompt.c_str(), limit,
                                 {ids.data(), ids.size()}, {text.data(), text.size()}))
                throw std::runtime_error("deplot C and C++ results differ");
            rejects([&] { task.run(input(chart, "unsupported question"), config); },
                    TRTMC_INVALID_ARGUMENT);
            rejects(
                [&] {
                    task.run(input(chart, prompt), {{"max_new_tokens", std::int64_t{1000000}}});
                },
                TRTMC_INVALID_CONFIG);
            pixels.front() = std::numeric_limits<float>::quiet_NaN();
            rejects([&] { task.run(input(chart, prompt), config); }, TRTMC_INVALID_ARGUMENT);
        }
        if (results.at(0) != results.back())
            throw std::runtime_error("deplot retained image or cache state after rejection");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
