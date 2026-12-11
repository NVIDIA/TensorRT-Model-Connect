/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dfine/runtime/pipeline.h"

#include "families/dfine/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace trtmc::dfine {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, int queries, int labels)
    : engine_(std::move(engine)), queries_(queries), labels_(labels) {
    if (!engine_ || !engine_->ok() || queries_ <= 0 || queries_ > 10000 || labels_ <= 0 ||
        labels_ > 10000)
        throw std::invalid_argument("dfine invalid engine or detection geometry");
}
internal::DetectedBoxesResult Pipeline::run(const internal::ImageToBoxesRequest& request,
                                            internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("dfine has no runtime configuration");
    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.height > 8192 || image.width > 8192 ||
        image.byte_size !=
            static_cast<std::uint64_t>(image.height) * image.width * 3 * sizeof(float))
        throw std::invalid_argument("dfine requires one contiguous float32 RGB image");
    const auto height = static_cast<int>(image.height), width = static_cast<int>(image.width);
    auto prepared = preprocess(static_cast<const float*>(image.data), height, width);
    Tensor input;
    input.data = prepared.data();
    input.shape = {1, 3, 640, 640};
    input.dtype = DType::kFloat32;
    const auto outputs = engine_->forward({{"pixel_values", input}});
    const auto output = [&](const char* name, int channels) {
        const auto found = outputs.find(name);
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, queries_, channels})
            throw std::runtime_error(std::string("dfine invalid output: ") + name);
        const auto* values = static_cast<const float*>(found->second.data);
        if (!std::all_of(values, values + found->second.numel(),
                         [](float x) { return std::isfinite(x); }))
            throw std::runtime_error(std::string("dfine nonfinite output: ") + name);
        return values;
    };
    const auto* logits = output("logits", labels_);
    const auto* boxes = output("pred_boxes", 4);
    std::vector<std::size_t> order(static_cast<std::size_t>(queries_) * labels_);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto compare = [&](std::size_t a, std::size_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    std::partial_sort(order.begin(), order.begin() + queries_, order.end(), compare);
    ObjectDetectionResult result;
    result.image_height = height;
    result.image_width = width;
    for (int i = 0; i < queries_; ++i) {
        const auto index = order[i];
        const auto* box = boxes + index / labels_ * 4;
        const float score = 1.0F / (1.0F + std::exp(-logits[index]));
        if (score <= 0.5F)
            continue;
        DetectionBox value;
        value.x_min = (box[0] - box[2] * 0.5F) * width;
        value.y_min = (box[1] - box[3] * 0.5F) * height;
        value.x_max = (box[0] + box[2] * 0.5F) * width;
        value.y_max = (box[1] + box[3] * 0.5F) * height;
        value.score = score;
        value.class_id = static_cast<int>(index % labels_);
        result.boxes.push_back(value);
    }
    return result;
}
} // namespace trtmc::dfine
