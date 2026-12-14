/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/uvdoc/runtime/pipeline.h"

#include "families/uvdoc/runtime/geometry.h"

#include <stdexcept>
namespace trtmc::uvdoc {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, int32_t height, int32_t width)
    : engine_(std::move(engine)), grid_height_(height), grid_width_(width) {
    if (!engine_ || !engine_->ok() || height < 2 || width < 2 ||
        !engine_->has_input("pixel_values") ||
        engine_->tensor_shape("pixel_values") != std::vector<int64_t>{1, 3, 712, 488} ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32)
        throw std::invalid_argument("uvdoc engine profile is invalid");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToImageEdit>(*this)};
}
ImageResult Pipeline::run(const internal::ImagesTextToImageEditRequest& request,
                          internal::ConfigView config) {
    internal::validate_config({}, config);
    if (request.images.size() != 1 || !request.prompt.empty() || !request.initial_latents.empty())
        throw std::invalid_argument("uvdoc requires one image, empty text and no initial latents");
    const auto& image = request.images[0];
    auto rgb = rgb_pixels(image);
    auto input =
        predictor_input(rgb, static_cast<int32_t>(image.height), static_cast<int32_t>(image.width));
    const auto outputs =
        engine_->forward({{"pixel_values", {input.data(), {1, 3, 712, 488}, DType::kFloat32}}});
    const auto found = outputs.find("mesh");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<int64_t>{1, 2, grid_height_, grid_width_})
        throw std::runtime_error("uvdoc mesh output is invalid");
    const auto* data = static_cast<const float*>(found->second.data);
    const std::vector<float> mesh(data, data + static_cast<size_t>(grid_height_) * grid_width_ * 2);
    ImageResult result;
    result.height = image.height;
    result.width = image.width;
    result.channels = 3;
    result.pixels = rectify(rgb, static_cast<int32_t>(image.height),
                            static_cast<int32_t>(image.width), mesh, grid_height_, grid_width_);
    return result;
}
} // namespace trtmc::uvdoc
