/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/upernet/runtime/image_preprocess.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_loader.h"
#include "trtmc/runtime/trt_backend.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

template <typename T>
void write(const std::string& path, const T* data, std::size_t count) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(data),
                 static_cast<std::streamsize>(count * sizeof(T)));
    if (!output)
        throw std::runtime_error("upernet failed to write test output");
}

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: upernet_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_PREFIX");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        auto owner = trtmc::load_task(argv[1], argv[2]);
        auto* task = dynamic_cast<trtmc::ISegmentation*>(owner.get());
        if (!task || std::string(task->task()) != "segmentation")
            throw std::runtime_error("upernet must expose the abstract segmentation Task");
        trtmc::BundleReader bundle(argv[1]);
        const auto config = nlohmann::json::parse(bundle.read_section("runtime.json"));
        trtmc::UpernetPreprocessConfig preprocessing;
        preprocessing.input_image_h = config.at("height");
        preprocessing.input_image_w = config.at("width");
        preprocessing.image_mean = config.at("image_mean").get<std::vector<float>>();
        preprocessing.image_std = config.at("image_std").get<std::vector<float>>();
        std::unique_ptr<trtmc::IBackend, decltype(&trtmc_destroy_backend)> backend(
            trtmc_create_backend(), trtmc_destroy_backend);
        const auto plan = bundle.read_section("engine.plan");
        auto module = backend->create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("upernet test could not load its engine through the backend");
        bool rejected = false;
        try {
            task->segment(nullptr, 0, 0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("upernet accepted an empty image");
        nlohmann::json results = nlohmann::json::array();
        std::vector<std::int32_t> first;
        for (std::size_t index = 0; index < requests.size(); ++index) {
            const auto& request = requests.at(index);
            const auto height = request.at("height").get<std::int32_t>();
            const auto width = request.at("width").get<std::int32_t>();
            std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3);
            std::ifstream image(request.at("path").get<std::string>(), std::ios::binary);
            image.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!image)
                throw std::runtime_error("upernet test image is truncated");
            const auto result = task->segment(pixels.data(), height, width);
            if (result.height != height || result.width != width ||
                result.mask.size() != static_cast<std::size_t>(height) * width)
                throw std::runtime_error("upernet returned wrong mask dimensions");
            if (index == 0)
                first = result.mask;
            if (index + 1 == requests.size() && result.mask != first)
                throw std::runtime_error("upernet retained image state between requests");
            const auto prefix = std::string(argv[4]) + std::to_string(index);
            write(prefix + ".mask", result.mask.data(), result.mask.size());
            auto values =
                trtmc::preprocess_upernet_image(pixels.data(), height, width, preprocessing);
            write(prefix + ".pixels", values.data(), values.size());
            trtmc::Tensor tensor;
            tensor.data = values.data();
            tensor.shape = {1, 3, preprocessing.input_image_h, preprocessing.input_image_w};
            tensor.dtype = trtmc::DType::kFloat32;
            const auto output = module->forward({{"pixel_values", tensor}});
            const auto& logits = output.at("logits");
            write(prefix + ".logits", static_cast<const float*>(logits.data), logits.numel());
            results.push_back({{"height", result.height}, {"width", result.width}});
            pixels[0] = std::numeric_limits<float>::quiet_NaN();
            rejected = false;
            try {
                task->segment(pixels.data(), height, width);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("upernet accepted a nonfinite image");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
