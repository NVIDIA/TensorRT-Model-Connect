/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zoedepth/runtime/pipeline.h"

#include "families/zoedepth/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::zoedepth {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> model) : model_(std::move(model)) {
    if (!model_ || !model_->ok())
        throw std::invalid_argument("zoedepth invalid engine");
    const auto inputs = model_->input_info();
    if (inputs.size() != 1 || inputs[0].name != "pixel_values" ||
        inputs[0].dtype != DType::kFloat32 ||
        inputs[0].shape != std::vector<std::int64_t>{1, 3, 384, 512})
        throw std::invalid_argument("zoedepth requires FP32 pixel_values with shape 1x3x384x512");
}
MonocularDepthResult Pipeline::estimate_depth(const float* pixels, int height, int width) {
    const std::lock_guard lock(execution_);
    auto values = preprocess(pixels, height, width);
    Tensor input;
    input.data = values.data();
    input.dtype = DType::kFloat32;
    input.shape = {1, 3, 384, 512};
    const auto outputs = model_->forward({{"pixel_values", input}});
    const auto found = outputs.find("predicted_depth");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{1, 1, 384, 512})
        throw std::runtime_error("zoedepth invalid predicted_depth output");
    const auto* depth = static_cast<const float*>(found->second.data);
    if (!std::all_of(depth, depth + 384 * 512, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("zoedepth nonfinite engine output");
    MonocularDepthResult result;
    result.depth = postprocess(depth, height, width);
    result.height = height;
    result.width = width;
    return result;
}
} // namespace trtmc::zoedepth
