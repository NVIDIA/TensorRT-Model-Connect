/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <trtmc/perception.hpp>

namespace {
nlohmann::json encode(const trtmc::DetectedBoxesResult& result) {
    const auto value = result.view();
    auto boxes = nlohmann::json::array();
    for (std::uint64_t index = 0; index < value.count; ++index) {
        const auto& item = value.boxes[index];
        boxes.push_back(
            {{"class_id", item.class_id},
             {"score", item.score},
             {"box", {item.box.x_min, item.box.y_min, item.box.x_max, item.box.y_max}}});
    }
    return {{"boxes", boxes}, {"height", value.image_height}, {"width", value.image_width}};
}

void expect_error(const trtmc::ImageToBoxes& task, const trtmc::ImageInput& image,
                  const trtmc::Config& config, trtmc_status status) {
    try {
        task.run({image}, config);
    } catch (const trtmc::Error& error) {
        if (error.code() == status)
            return;
        throw;
    }
    throw std::runtime_error("dfine accepted an invalid SDK request");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: dfine_e2e BUNDLE RUNTIME_ROOT INPUTS_JSON");
        std::ifstream file(argv[3]);
        const auto inputs = nlohmann::json::parse(file);
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        const auto tasks = model.tasks();
        if (tasks.size() != 1 || tasks[0].id != trtmc::ImageToBoxes::kTask || tasks[0].major != 1 ||
            tasks[0].minor != 0)
            throw std::runtime_error("dfine must advertise image_to_boxes v1.0");
        const auto task = model.task<trtmc::ImageToBoxes>();
        if (!task.config_fields().empty())
            throw std::runtime_error("dfine must have no runtime Config fields");

        auto outputs = nlohmann::json::array();
        std::vector<float> first;
        std::uint32_t first_h = 0, first_w = 0;
        for (const auto& item : inputs) {
            const int h = item.at("height"), w = item.at("width");
            if (h <= 0 || w <= 0 || h > 8192 || w > 8192)
                throw std::invalid_argument("invalid fixture geometry");
            std::vector<float> pixels(static_cast<std::size_t>(h) * w * 3);
            std::ifstream input(item.at("file").get<std::string>(), std::ios::binary);
            input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
            if (!input)
                throw std::runtime_error("cannot read RGB fixture");
            if (outputs.empty()) {
                first = pixels;
                first_h = h;
                first_w = w;
            }
            trtmc::ImageInput image({pixels.data(), pixels.size()}, h, w);
            outputs.push_back(encode(task.run({image})));
        }
        if (first.empty())
            throw std::runtime_error("dfine fixture list is empty");
        const trtmc::ImageInput valid({first.data(), first.size()}, first_h, first_w);
        auto invalid = valid;
        invalid.wire.data = nullptr;
        expect_error(task, invalid, {}, TRTMC_INVALID_ARGUMENT);
        invalid = valid;
        invalid.wire.height = 0;
        expect_error(task, invalid, {}, TRTMC_INVALID_ARGUMENT);
        invalid = valid;
        invalid.wire.byte_size -= sizeof(float);
        expect_error(task, invalid, {}, TRTMC_INVALID_ARGUMENT);
        invalid = valid;
        invalid.wire.format = TRTMC_IMAGE_UINT8;
        invalid.wire.byte_size = first.size();
        expect_error(task, invalid, {}, TRTMC_INVALID_ARGUMENT);
        const float original = first[0];
        first[0] = std::numeric_limits<float>::quiet_NaN();
        expect_error(task, valid, {}, TRTMC_INVALID_ARGUMENT);
        first[0] = 1.1F;
        expect_error(task, valid, {}, TRTMC_INVALID_ARGUMENT);
        first[0] = original;
        trtmc::Config config;
        config.add("score_threshold", 0.1);
        expect_error(task, valid, config, TRTMC_INVALID_CONFIG);
        if (encode(task.run({valid})) != outputs.at(0))
            throw std::runtime_error("dfine state leaked after rejected input");
        std::cout << outputs.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
