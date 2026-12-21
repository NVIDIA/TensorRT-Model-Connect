/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <trtmc/trtmc.hpp>
#include <vector>

namespace {

template <class Call>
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

trtmc::LabelScoresResult classify(const char* bundle, const char* root, const char* path,
                                  int height, int width) {
    if (height <= 0 || width <= 0 || height > 8192 || width > 8192 || height * width > 16777216)
        throw std::invalid_argument("Invalid PVT image dimensions");
    std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float)) ||
        input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Expected exactly HEIGHT x WIDTH x 3 float32 pixels");

    trtmc::LoadOptions options;
    options.runtime_root = root;
    const auto model = trtmc::Model::load(bundle, options);
    if (!model.supports<trtmc::ImageToClassScores>() || model.tasks().size() != 1 ||
        model.info().bundle_task != trtmc::ImageToClassScores::kTask)
        throw std::runtime_error("Unexpected PVT Task bindings");
    const auto task = model.task<trtmc::ImageToClassScores>();
    if (!task.config_fields().empty())
        throw std::runtime_error("PVT should expose no configuration fields");

    const trtmc::ImageInput image({pixels.data(), pixels.size()}, height, width);
    auto first = task.run({image});
    const auto scores = first.scores();
    if (scores.size() != 1000 || first.kind() != TRTMC_SCORE_LOGIT)
        throw std::runtime_error("Expected PVT Tiny logits");
    const std::vector<float> snapshot(scores.begin(), scores.end());

    const trtmc::ImageInput empty(trtmc::Span<const float>{}, 0, 0);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({empty}); });
    const trtmc::ImageInput short_image({pixels.data(), pixels.size() - 1}, height, width);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({short_image}); });
    const std::uint8_t rgb[] = {1, 2, 3};
    const trtmc::ImageInput bytes(trtmc::Span<const std::uint8_t>{rgb}, 1, 1);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({bytes}); });
    const float invalid[] = {0, std::numeric_limits<float>::infinity(), 0};
    const trtmc::ImageInput nonfinite(trtmc::Span<const float>{invalid}, 1, 1);
    expect_error(TRTMC_INVALID_ARGUMENT, [&] { task.run({nonfinite}); });
    expect_error(TRTMC_INVALID_CONFIG, [&] { task.run({image}, {{"unknown", true}}); });

    const auto matches = [&](const trtmc::LabelScoresResult& result) {
        const auto values = result.scores();
        return std::equal(snapshot.begin(), snapshot.end(), values.begin(), values.end());
    };
    if (!matches(task.run({image}, trtmc::Config{})))
        throw std::runtime_error("PVT retry changed the scores after a rejected request");
    std::fill(pixels.begin(), pixels.end(), pixels.front() < 0.5F ? 1.0F : 0.0F);
    if (matches(task.run({image})) || !matches(first))
        throw std::runtime_error("PVT results were not independent across requests");
    return first;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("usage: BUNDLE RUNTIME_ROOT RGB_F32 HEIGHT WIDTH");
        // Only the result owner survives the model, Task and input scopes.
        const auto result =
            classify(argv[1], argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]));
        const auto scores = result.scores();
        const auto labels = result.labels();
        if (labels.size() != scores.size() || !result.vocabulary_id().empty())
            throw std::runtime_error("Unexpected PVT Tiny vocabulary");
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < scores.size(); ++i) {
            if (!std::isfinite(scores[i]) || labels[i].empty())
                throw std::runtime_error("Invalid PVT Tiny result");
            std::cout << scores[i] << '\t' << labels[i] << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
