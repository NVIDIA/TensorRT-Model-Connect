/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sapiens2/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::sapiens2 {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape) {
    Tensor t;
    t.data = data;
    t.shape = std::move(shape);
    t.dtype = DType::kFloat32;
    return t;
}
const Tensor& output(const TensorMap& values, const char* name,
                     const std::vector<std::int64_t>& shape) {
    const auto found = values.find(name);
    if (found == values.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("sapiens2 invalid engine output: ") + name);
    return found->second;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> pose, std::unique_ptr<ITrtModule> postprocess,
                   std::array<float, 3> mean, std::array<float, 3> std)
    : pose_(std::move(pose)), post_(std::move(postprocess)), mean_(mean), std_(std) {
    if (!pose_ || !post_ || !pose_->ok() || !post_->ok())
        throw std::invalid_argument("sapiens2 requires pose and keypoint engines");
    for (int c = 0; c < 3; ++c)
        if (!(mean_[c] >= 0 && mean_[c] <= 1 && std_[c] >= 1e-6F && std_[c] <= 1))
            throw std::invalid_argument("sapiens2 invalid normalization constants");
}
KeypointDetectionResult Pipeline::detect_keypoints(const KeypointDetectionRequest& request) {
    const std::lock_guard<std::mutex> lock(pose_mutex_);
    if (!request.pixels.data() || request.height < 2 || request.width < 2 ||
        request.height > 8192 || request.width > 8192 ||
        request.pixels.size() != static_cast<std::size_t>(request.height) * request.width * 3 ||
        request.regions.size() > 16)
        throw std::invalid_argument(
            "sapiens2 requires a 2..8192 pixel RGB image and at most sixteen regions");
    if (!std::all_of(request.pixels.begin(), request.pixels.end(),
                     [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }))
        throw std::invalid_argument("sapiens2 RGB pixels must be finite and in [0,1]");
    auto regions = request.regions;
    if (regions.empty())
        regions.push_back(
            {0, 0, static_cast<float>(request.width), static_cast<float>(request.height)});
    for (const auto& r : regions)
        if (!std::all_of(r.begin(), r.end(), [](float x) { return std::isfinite(x); }) ||
            r[0] < 0 || r[1] < 0 || r[2] <= 0 || r[3] <= 0 ||
            static_cast<double>(r[0]) + r[2] > request.width ||
            static_cast<double>(r[1]) + r[3] > request.height)
            throw std::invalid_argument(
                "sapiens2 regions must have positive dimensions and fit inside the source image");
    KeypointDetectionResult result;
    result.height = request.height;
    result.width = request.width;
    for (const auto& r : regions) {
        const auto crop = crop_geometry(r);
        auto pixels = preprocess_image(request.pixels.data(), request.height, request.width, crop,
                                       mean_, std_);
        const auto pose =
            pose_->forward({{"pixel_values", tensor(pixels.data(), {1, 3, 1024, 768})}});
        const auto decoded =
            post_->forward({{"heatmaps", output(pose, "heatmaps", {1, 308, 256, 192})}});
        const auto* points =
            static_cast<const float*>(output(decoded, "keypoints", {1, 308, 2}).data);
        const auto* scores = static_cast<const float*>(output(decoded, "scores", {1, 308}).data);
        KeypointInstance instance;
        instance.box = {r[0], r[1], r[0] + r[2], r[1] + r[3]};
        for (int i = 0; i < 308; ++i) {
            if (!std::isfinite(scores[i]))
                throw std::runtime_error("sapiens2 returned nonfinite confidence");
            if (scores[i] <= 0)
                continue;
            const float x = points[2 * i] / 191.F * crop.width + crop.center_x - 0.5F * crop.width;
            const float y =
                points[2 * i + 1] / 255.F * crop.height + crop.center_y - 0.5F * crop.height;
            if (!std::isfinite(x) || !std::isfinite(y))
                throw std::runtime_error("sapiens2 returned nonfinite coordinates");
            instance.keypoints.push_back({x, y, scores[i], i});
        }
        result.instances.push_back(std::move(instance));
    }
    return result;
}
} // namespace trtmc::sapiens2
