/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dab_detr/runtime/box_decode.h"
#include "families/dab_detr/runtime/image_preprocess_seam.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

template <typename Fn>
void require_rejection(Fn run, std::string_view expected) {
    try {
        run();
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("Expected rejection: " + std::string(expected));
}

void check_invalid_inputs() {
    using namespace trtmc::dab_detr;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float boxes[]{0.25F, 0.5F, 0.25F, 0.5F, 0.75F, 0.5F, 0.25F, 0.5F};
    for (const float bad : {nan, inf}) {
        const float logits[]{bad, -1000.F};
        require_rejection([&] { decode_boxes(logits, boxes, 2, 1, 200, 400); },
                          "invalid logits or boxes");
    }
    const float logits[]{3.F, -1000.F};
    const float bad_boxes[]{0.25F, 0.5F, 0.25F, 0.5F, nan, 0.5F, 0.25F, 0.5F};
    require_rejection([&] { decode_boxes(logits, bad_boxes, 2, 1, 200, 400); },
                      "invalid logits or boxes");

    PreprocessConfig config;
    config.input_image_h = 2;
    config.input_image_w = 2;
    config.shortest_edge = 2;
    config.longest_edge = 2;
    for (const float bad : {nan, inf, -0.001F, 1.001F}) {
        const float pixels[]{0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, bad};
        require_rejection([&] { preprocess_image(pixels, 2, 2, config); },
                          "RGB pixels must be finite and within [0, 1]");
    }
    config.image_std[1] = 1e-40F;
    const float pixels[12]{};
    require_rejection([&] { preprocess_image(pixels, 2, 2, config); },
                      "normalization is invalid in float32");
}

void check_resize_limits() {
    using namespace trtmc::dab_detr;
    PreprocessConfig config;
    config.input_image_h = 640;
    config.input_image_w = 1332;
    const auto fit = compute_resize_shape(400, 1332, config);
    if (fit.height != 400 || fit.width != 1332)
        throw std::runtime_error("capped resize must preserve the fitting original image");

    config.input_image_w = 640;
    require_rejection([&] { validate_preprocess_config(config); },
                      "image profile cannot fit a resized image");

    config.input_image_h = 1333;
    config.input_image_w = 1333;
    const auto oversized = compute_resize_shape(600, 1334, config);
    if (oversized.height != 600 || oversized.width != 1334)
        throw std::runtime_error("capped resize changed the reference dimensions");
    const std::vector<float> pixels(600U * 1334 * 3);
    try {
        preprocess_image(pixels.data(), 600, 1334, config);
        throw std::runtime_error("oversized resize was accepted");
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find("600x1334 exceeds the engine input limit 1333x1333") ==
            std::string::npos)
            throw;
    }
}

} // namespace

int main() {
    const float logits[]{-2.F, 3.F, 2.F, -1000.F};
    const float boxes[]{0.25F, 0.5F, 0.25F, 0.5F, 0.75F, 0.5F, 0.25F, 0.5F};
    const auto output = trtmc::dab_detr::decode_boxes(logits, boxes, 2, 2, 200, 400);
    if (output.size() != 2 || output[0].class_id != 1 || output[1].class_id != 0 ||
        std::abs(output[0].score - 0.952574F) > 1e-6F || output[0].x_min != 50.F ||
        output[0].y_min != 50.F || output[0].x_max != 150.F || output[0].y_max != 150.F)
        throw std::runtime_error("flattened sigmoid ranking or absolute xyxy conversion differs");

    float many_logits[102]{};
    float many_boxes[408]{};
    const auto limited = trtmc::dab_detr::decode_boxes(many_logits, many_boxes, 102, 1, 1, 1);
    if (limited.size() != 100)
        throw std::runtime_error("the processor retains at most 100 query/class pairs");

    check_invalid_inputs();
    check_resize_limits();
}
