/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt/runtime/image_preprocess.h"
#include "trtmc/bundle.h"
#include "trtmc/trtmc.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

template <typename Call>
void expect_error(trtmc_status expected, Call call) {
    try {
        call();
    } catch (const trtmc::Error& error) {
        if (error.code() == expected)
            return;
        throw;
    }
    throw std::runtime_error("PVT accepted an invalid request");
}

// Preserve the original probability oracle while the SDK returns raw logits.
nlohmann::json classification(const trtmc::LabelScoresResult& result) {
    const auto scores = result.scores();
    if (result.kind() != TRTMC_SCORE_LOGIT || scores.empty())
        throw std::runtime_error("PVT must return nonempty logits");
    const auto top = std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (const auto value : scores)
        sum += std::exp(static_cast<double>(value) - *top);
    return {{"logits", std::vector<float>(scores.begin(), scores.end())},
            {"top_class", top - scores.begin()},
            {"top_score", static_cast<float>(1 / sum)},
            {"labels", result.labels()},
            {"vocabulary_id", result.vocabulary_id()}};
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: pvt_e2e BUNDLE RUNTIME_ROOT REQUESTS_JSON OUTPUT_DIRECTORY");
        std::ifstream input(argv[3]);
        const auto requests = nlohmann::json::parse(input);
        const trtmc::BundleReader bundle(argv[1]);
        const auto data = bundle.read_section("runtime.json");
        const auto json = nlohmann::json::parse(data.begin(), data.end());
        trtmc::PvtPreprocessConfig preprocess;
        preprocess.input_image_h = preprocess.input_image_w = json.at("image_size");
        preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
        preprocess.image_std = json.at("image_std").get<std::vector<float>>();
        preprocess.resample =
            static_cast<trtmc::PvtResample>(json.at("resample").get<std::int32_t>());
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto tasks = model.tasks();
        if (model.info().bundle_task != trtmc::ImageToClassScores::kTask || tasks.size() != 1 ||
            tasks.front().id != trtmc::ImageToClassScores::kTask || tasks.front().major != 1 ||
            !model.supports<trtmc::ImageToClassScores>())
            throw std::runtime_error("PVT must expose only image_to_class_scores v1");
        const auto task = model.task<trtmc::ImageToClassScores>();
        if (!task.config_fields().empty())
            throw std::runtime_error("PVT unexpectedly advertises runtime configuration");
        nlohmann::json results = nlohmann::json::array();
        std::size_t index = 0;
        for (const auto& request : requests) {
            auto pixels = request.at("pixels").get<std::vector<float>>();
            const auto height = request.at("height").get<std::int32_t>();
            const auto width = request.at("width").get<std::int32_t>();
            if (height <= 0 || width <= 0 ||
                pixels.size() != static_cast<std::size_t>(height) * width * 3)
                throw std::invalid_argument("PVT test request has invalid image storage");
            const auto normalized =
                trtmc::preprocess_pvt_image(pixels.data(), height, width, preprocess);
            std::ofstream output(std::string(argv[4]) + "/preprocess-" + std::to_string(index++) +
                                     ".bin",
                                 std::ios::binary);
            output.write(reinterpret_cast<const char*>(normalized.data()),
                         normalized.size() * sizeof(float));
            if (!output)
                throw std::runtime_error("PVT could not save preprocessing boundary");
            const trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
            results.push_back(classification(task.run({image})));
        }

        const auto& first = requests.at(0);
        auto pixels = first.at("pixels").get<std::vector<float>>();
        const trtmc::ImageInput image({pixels.data(), pixels.size()}, first.at("height"),
                                      first.at("width"));
        const auto retained = task.run({image});
        const trtmc::ImageInput empty(trtmc::Span<const float>{}, 0, 0);
        expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({empty}); });
        expect_error(TRTMC_INVALID_CONFIG, [&] { task.run({image}, {{"unknown", true}}); });
        const float invalid[] = {0, std::numeric_limits<float>::quiet_NaN(), 0};
        const trtmc::ImageInput nonfinite(trtmc::Span<const float>{invalid}, 1, 1);
        expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({nonfinite}); });
        if (classification(task.run({image})) != results.at(0))
            throw std::runtime_error("PVT state leaked after a rejected request");
        const float black[] = {0, 0, 0};
        const trtmc::ImageInput different(trtmc::Span<const float>{black}, 1, 1);
        task.run({different});
        if (classification(retained) != results.at(0))
            throw std::runtime_error("A later PVT request overwrote a retained result");
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
